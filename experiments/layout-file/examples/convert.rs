//! Convert a model for serving: build its layout, save it, and check the saved file
//! before it takes its place.
//!
//! ```text
//! cargo run --release --manifest-path experiments/layout-file/Cargo.toml \
//!     --example convert -- MODEL CONFIG LAYOUT.twl [--calibration ROWS.f64] [--bound FEAT:MIN:MAX[:nan]]...
//! ```
//!
//! loads `MODEL`, its format by its extension, with the grouping configuration
//! `CONFIG`; saves the forest's layout to `LAYOUT.twl.new`; loads that file with
//! `Forest::load_layout`; compares its predictions with the forest's, bit for bit,
//! on generated rows, single and in groups; and only then renames it to
//! `LAYOUT.twl`. Loading validates that a layout is safe to run, not that it predicts
//! as its source model does, which is what the comparison is for. The text and array
//! caps are raised to 1 GiB, as a large model needs.

use std::error::Error;
use treewalker_gbdt::{Calibration, FeatureBound, Forest, LoadOptions};

/// Rows to compare on, in each grouping.
const ROWS: usize = 4096;

fn read_calibration(path: &str) -> Result<Vec<f64>, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    if !bytes.len().is_multiple_of(size_of::<f64>()) {
        return Err(format!(
            "calibration file {path}: byte length {} is not a multiple of 8",
            bytes.len()
        )
        .into());
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect())
}

fn parse_bound(spec: &str) -> Result<FeatureBound, Box<dyn Error>> {
    let parts: Vec<&str> = spec.split(':').collect();
    let (feat, min, max, allow_nan) = match parts.as_slice() {
        [f, lo, hi] => (
            f.parse::<usize>()?,
            lo.parse::<f64>()?,
            hi.parse::<f64>()?,
            false,
        ),
        [f, lo, hi, "nan"] => (
            f.parse::<usize>()?,
            lo.parse::<f64>()?,
            hi.parse::<f64>()?,
            true,
        ),
        _ => {
            return Err(format!(
                "invalid --bound {spec:?}: expected FEAT:MIN:MAX or FEAT:MIN:MAX:nan"
            )
            .into());
        }
    };
    Ok(FeatureBound::non_nan(feat, min, max)?.with_nan(allow_nan))
}

fn usage() -> ! {
    eprintln!(
        "usage: convert MODEL CONFIG LAYOUT.twl [--calibration ROWS.f64] [--bound FEAT:MIN:MAX[:nan]]..."
    );
    std::process::exit(2);
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        usage();
    }
    let (model, config, layout) = (&args[0], &args[1], &args[2]);
    let mut cal_path: Option<&str> = None;
    let mut bounds: Vec<FeatureBound> = Vec::new();
    let mut i = 3;
    while i < args.len() {
        match args.get(i).map(String::as_str) {
            Some("--calibration") => {
                let Some(path) = args.get(i + 1) else {
                    usage();
                };
                if cal_path.replace(path.as_str()).is_some() {
                    return Err("--calibration given more than once".into());
                }
                i += 2;
            }
            Some("--bound") => {
                let Some(spec) = args.get(i + 1) else {
                    usage();
                };
                bounds.push(parse_bound(spec)?);
                i += 2;
            }
            _ => usage(),
        }
    }
    let options = LoadOptions {
        max_json_bytes: 1 << 30,
        max_binary_array_bytes: 1 << 30,
        ..LoadOptions::default()
    };
    let cal_rows = cal_path.map(read_calibration).transpose()?;
    // Always compare the saved layout against the unpruned, uncalibrated source model.
    let unpruned = Forest::load_with(model, config, &options)?;
    let forest = if !bounds.is_empty() {
        Forest::load_pruned(
            model,
            config,
            &bounds,
            cal_rows.as_deref().map(Calibration::new),
            &options,
        )?
    } else if let Some(rows) = &cal_rows {
        Forest::load_calibrated(model, config, Calibration::new(rows), &options)?
    } else {
        unpruned.clone()
    };
    // Beside the destination, so that the rename stays within one file system.
    let new = format!("{layout}.new");
    forest.save_layout(&new)?;
    let saved = Forest::load_layout(&new)?;
    if saved.feature_bounds() != forest.feature_bounds() {
        std::fs::remove_file(&new)?;
        return Err(format!("{new} did not preserve declared feature bounds").into());
    }
    let widest = unpruned.config().max_group_width().min(ROWS);
    let mut widths = vec![1, widest];
    widths.dedup();
    for width in widths {
        let rows = rows(&unpruned, &bounds, width);
        let predict = |target: &Forest| {
            let mut out = vec![0.0; rows.len() / target.config().n_features()];
            target.predictor().predict_fixed(&rows, width, &mut out);
            out
        };
        let (expected, actual) = (predict(&unpruned), predict(&saved));
        if let Some(row) =
            (0..expected.len()).find(|&i| expected[i].to_bits() != actual[i].to_bits())
        {
            std::fs::remove_file(&new)?;
            return Err(format!(
                "{new} predicts {} where {model} predicts {}, at row {row} in groups of {width}",
                actual[row], expected[row]
            )
            .into());
        }
    }
    if let Some(cal) = &cal_rows
        && !cal.is_empty()
    {
        let n = cal.len() / unpruned.config().n_features();
        let (mut expected, mut actual) = (vec![0.0; n], vec![0.0; n]);
        unpruned.predictor().predict_fixed(cal, 1, &mut expected);
        saved.predictor().predict_fixed(cal, 1, &mut actual);
        if let Some(row) =
            (0..expected.len()).find(|&i| expected[i].to_bits() != actual[i].to_bits())
        {
            std::fs::remove_file(&new)?;
            return Err(format!(
                "{new} predicts {} where {model} predicts {}, at calibration row {row}",
                actual[row], expected[row]
            )
            .into());
        }
    }
    std::fs::rename(&new, layout)?;
    let scope = if bounds.is_empty() {
        "generated rows"
    } else {
        "in-bound generated rows"
    };
    println!(
        "{layout}: {} bytes; predicts as {model} on {scope}, alone and in groups of {widest}",
        std::fs::metadata(layout)?.len()
    );
    Ok(())
}

/// About [`ROWS`] rows for `forest` in groups of `width`, as its configuration has
/// them: a group's constant features take one value, and its monotonic ones run in
/// their direction, without missing values. The values are missing, small whole
/// numbers, as categories are, or fractions in ±1,000.
fn clamp_to_bound(x: f64, b: &FeatureBound) -> f64 {
    if x.is_nan() {
        if b.allow_nan() {
            return f64::NAN;
        }
        return b.min().clamp(-1000.0, 1000.0).max(b.min()).min(b.max());
    }
    x.clamp(b.min(), b.max())
}

fn rows(forest: &Forest, bounds: &[FeatureBound], width: usize) -> Vec<f64> {
    let config = forest.config();
    let n = config.n_features();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut value = || match next() % 8 {
        0 => f64::NAN,
        1..=4 => (next() % 4096) as f64,
        _ => (next() % 2_000_000) as f64 / 1000.0 - 1000.0,
    };
    let mut rows = vec![0.0; ROWS / width * width * n];
    for group in rows.chunks_mut(width * n) {
        let constant: Vec<f64> = (0..n).map(|_| value()).collect();
        for row in group.chunks_mut(n) {
            for (f, x) in row.iter_mut().enumerate() {
                *x = if config.is_varying(f) {
                    value()
                } else {
                    constant[f]
                };
            }
        }
        for b in bounds {
            for row in group.chunks_mut(n) {
                row[b.feature()] = clamp_to_bound(row[b.feature()], b);
            }
        }
        for f in 0..n {
            let (up, down) = (config.is_increasing(f), config.is_decreasing(f));
            if up || down {
                let mut sorted: Vec<f64> = group
                    .chunks(n)
                    .map(|row| {
                        if row[f].is_nan() {
                            bounds
                                .iter()
                                .find(|b| b.feature() == f)
                                .map_or(0.0, |b| clamp_to_bound(0.0, b))
                        } else {
                            row[f]
                        }
                    })
                    .collect();
                sorted.sort_by(f64::total_cmp);
                if down {
                    sorted.reverse();
                }
                for (row, x) in group.chunks_mut(n).zip(sorted) {
                    row[f] = x;
                }
            }
        }
    }
    rows
}
