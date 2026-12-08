//! Public import contract, independent Treelite/GTIL fixtures, and malformed input guards.
#![expect(clippy::float_cmp, reason = "exact hand-computable expectations")]

mod common;

use common::bits::bits;
use common::fixtures::{self, bytes, values};
use serde::Deserialize;
use simd_json::{OwnedValue as Value, prelude::*};
use std::io::Cursor;
use treewalker_gbdt::research::Ablation;
use treewalker_gbdt::{
    Calibration, FeatureBound, Forest, LoadError, LoadOptions, ModelFormat, WalkerConfig,
};

fn config(width: usize) -> WalkerConfig {
    WalkerConfig::builder(2)
        .max_group_width(width)
        .varying([0])
        .build()
        .unwrap()
}
fn load(name: &str, format: ModelFormat, width: usize) -> Result<Forest, LoadError> {
    Forest::from_bytes(&bytes(name), format, config(width), &LoadOptions::default())
}
fn model_json() -> Value {
    simd_json::to_owned_value(&mut bytes("sigmoid_f64.json")).unwrap()
}
fn parse_json(v: &Value) -> Result<Forest, LoadError> {
    Forest::from_bytes(
        &simd_json::to_vec(v).unwrap(),
        ModelFormat::TreeliteJson,
        config(128),
        &LoadOptions::default(),
    )
}
/// Predict each 128-row block of the two-feature fixture data in groups of `width` rows.
fn predict_blocks(forest: &Forest, data: &[f64], width: usize, out: &mut [f64]) {
    let mut p = forest.predictor();
    for (block, out) in data.chunks(128 * 2).zip(out.chunks_mut(128)) {
        p.predict_fixed(block, width, out);
    }
}
/// As [`predict_blocks`], through the research timed build with `ablation`.
fn predict_blocks_ablated(
    forest: &Forest,
    ablation: Ablation,
    data: &[f64],
    width: usize,
    out: &mut [f64],
) {
    let mut r = forest.research_predictor(ablation);
    for (block, out) in data.chunks(128 * 2).zip(out.chunks_mut(128)) {
        for (rows, out) in block.chunks(width * 2).zip(out.chunks_mut(width)) {
            r.predict_group(rows, out);
        }
    }
}
fn check(actual: &[f64], expected: &[f64], atol: f64, rtol: f64, context: &str) {
    for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
        assert!(
            x.is_finite() && (x - y).abs() <= rtol.mul_add(y.abs(), atol),
            "{context}: row {i}: {x} != {y}"
        );
    }
}
#[derive(Deserialize)]
struct Manifest {
    models: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    json: bool,
    atol: f64,
    rtol: f64,
}

#[test]
fn independent_oracles_all_formats_paths_and_workspace_widths() {
    let manifest: Manifest = simd_json::serde::from_slice(&mut bytes("manifest.json")).unwrap();
    let data = values("data.bin");
    let rows = data.len() / 2;
    for case in manifest.models {
        let expected = values(&format!("{}_reference.bin", case.name));
        for (extension, format) in [
            ("bin", ModelFormat::TreeliteBinaryV4),
            ("json", ModelFormat::TreeliteJson),
        ] {
            if extension == "json" && !case.json {
                continue;
            }
            let name = format!("{}.{extension}", case.name);
            for width in [1, 16, 17, 32, 33, 64, 65, 128] {
                let forest = load(&name, format, width).unwrap();
                let mut actual = vec![0.0; rows];
                forest.predict_full_walk(&data, &mut actual);
                check(&actual, &expected, case.atol, case.rtol, &name);
                predict_blocks(&forest, &data, width, &mut actual);
                check(&actual, &expected, case.atol, case.rtol, &name);
                for ablation in [
                    Ablation::default(),
                    Ablation {
                        disable_varying_precompute: true,
                        ..Default::default()
                    },
                    Ablation {
                        disable_predicate_sweep: true,
                        ..Default::default()
                    },
                    Ablation {
                        disable_g1_constant: true,
                        disable_width_dispatch: true,
                        ..Default::default()
                    },
                ] {
                    predict_blocks_ablated(&forest, ablation, &data, width, &mut actual);
                    check(&actual, &expected, case.atol, case.rtol, &name);
                }
            }
        }
    }
}

#[test]
fn leaves_past_the_126_bit_rule_use_the_wide_layout() {
    // Leaf exponents 2^-997 apart leave no 126-bit fixed point, so the layout uses
    // the wide accumulator.
    let mut model = simd_json::to_owned_value(&mut bytes("identity.json")).unwrap();
    model["trees"][0]["nodes"][1]["leaf_value"] = 1e300.into();
    model["trees"][1]["nodes"][1]["leaf_value"] = 1e-300.into();
    let json = simd_json::to_vec(&model).unwrap();
    let forest = Forest::from_bytes(
        &json,
        ModelFormat::TreeliteJson,
        config(128),
        &LoadOptions::default(),
    )
    .unwrap();
    // The wide accumulator's leaf table holds each leaf's first slot and three
    // digits: 16 bytes per leaf.
    let leaves = forest.nodes().iter().filter(|n| n.is_leaf()).count();
    assert_eq!(forest.layout_stats().leaf_bytes, 16 * leaves);
    let data = values("data.bin");
    let rows = data.len() / 2;
    let mut partial = vec![0.0; rows];
    forest.predictor().predict_fixed(&data, 128, &mut partial);
    assert!(partial.iter().any(|&v| v == 1e300));
}

#[test]
fn native_random_forest_and_hand_computable_aggregation() {
    let forest = load("random_forest.bin", ModelFormat::TreeliteBinaryV4, 128).unwrap();
    let data = values("rf_native_data.bin");
    let expected = values("rf_native_reference.bin");
    let mut actual = vec![0.0; expected.len()];
    forest.predict_full_walk(&data, &mut actual);
    check(&actual, &expected, 1e-14, 1e-14, "sklearn");
    let forest = load("average_base.bin", ModelFormat::TreeliteBinaryV4, 128).unwrap();
    let mut result = [0.0];
    forest.predictor().predict_group(&[0.0, 0.0], &mut result);
    assert_eq!(result, [3.375]);
}

#[test]
fn file_reader_and_memory_loaders() {
    let cfg = fixtures::path("walker_config.json");
    let a = Forest::load(fixtures::path("sigmoid_f64.bin"), &cfg).unwrap();
    let b = Forest::from_reader(
        Cursor::new(bytes("sigmoid_f64.bin")),
        ModelFormat::TreeliteBinaryV4,
        config(128),
        &LoadOptions::default(),
    )
    .unwrap();
    let c = Forest::load(fixtures::path("sigmoid_f64.json"), &cfg).unwrap();
    let d = Forest::load_with(
        fixtures::path("sigmoid_f64.bin"),
        &cfg,
        &LoadOptions::default(),
    )
    .unwrap();
    let input = values("data.bin");
    let expected = values("sigmoid_f64_reference.bin");
    for f in [a, b, c, d] {
        let mut output = vec![0.0; expected.len()];
        f.predict_full_walk(&input, &mut output);
        check(&output, &expected, 1e-14, 0.0, "loader");
    }
    assert!(matches!(
        Forest::load("missing.bin", &cfg),
        Err(LoadError::Io(_))
    ));
    assert!(matches!(
        Forest::load("unknown.format", &cfg),
        Err(LoadError::Unsupported(_))
    ));
    let mut config_file = bytes("walker_config.json");
    let _: WalkerConfig = WalkerConfig::from_json(&config_file).unwrap();
    config_file.truncate(10);
    assert!(WalkerConfig::from_json(&config_file).is_err());
    assert_eq!(WalkerConfig::from_file(&cfg).unwrap().n_features(), 2);
    assert!(matches!(
        WalkerConfig::from_file("missing.json"),
        Err(LoadError::Io(_))
    ));
}

#[test]
fn grouping_schema_and_configuration_validation() {
    let schema = br#"{"n_features":4,"max_group_width":14,"varying_features":[1,2,3],"mono_inc_features":[3],"mono_dec_features":[1]}"#;
    let parsed = WalkerConfig::from_json(schema).unwrap();
    assert_eq!((parsed.n_features(), parsed.max_group_width()), (4, 14));
    let roles = |c: &WalkerConfig| {
        (0..=c.n_features())
            .map(|f| (c.is_varying(f), c.is_increasing(f), c.is_decreasing(f)))
            .collect::<Vec<_>>()
    };
    let varying = (true, false, false);
    let (inc, dec, constant) = (
        (true, true, false),
        (true, false, true),
        (false, false, false),
    );
    assert_eq!(roles(&parsed), [constant, dec, varying, inc, constant]);
    // The builder gives the same configuration, and monotonic features imply varying.
    let built = WalkerConfig::builder(4)
        .max_group_width(14)
        .varying([2])
        .increasing([3])
        .decreasing([1])
        .build()
        .unwrap();
    assert_eq!(built, parsed);
    let all = WalkerConfig::builder(3)
        .max_group_width(1)
        .all_varying()
        .increasing([0])
        .build()
        .unwrap();
    assert_eq!(roles(&all), [inc, varying, varying, constant]);
    let builder = |nf: usize| WalkerConfig::builder(nf).max_group_width(1).varying([]);
    // Treelite's num_feature is a 32-bit signed integer.
    for nf in [0, i32::MAX as usize + 1, usize::MAX] {
        assert!(builder(nf).build().is_err());
    }
    for nf in [65, 128, 300, i32::MAX as usize] {
        let c = builder(nf)
            .varying([nf - 1])
            .increasing([0])
            .build()
            .unwrap();
        assert!(c.is_varying(nf - 1) && c.is_varying(0) && c.is_increasing(0));
        assert!(!c.is_varying(nf / 2) && !c.is_varying(nf) && !c.is_decreasing(0));
    }
    // Equal role sets compare equal however they were declared.
    let listed = builder(130).varying(0..130).build().unwrap();
    let all = WalkerConfig::builder(130)
        .max_group_width(1)
        .all_varying()
        .build()
        .unwrap();
    assert_eq!(listed, all);
    assert_eq!(
        builder(300).varying([5, 299]).build().unwrap(),
        builder(300).varying([299, 5]).build().unwrap()
    );
    assert_ne!(
        builder(300).varying([299]).increasing([5]).build().unwrap(),
        builder(300).varying([5, 299]).build().unwrap()
    );
    assert!(builder(1).max_group_width(0).build().is_err());
    for width in [129, 1_000_000, usize::MAX] {
        assert!(builder(1).max_group_width(width).build().is_ok());
    }
    let reject = |b: treewalker_gbdt::WalkerConfigBuilder, expected: &str| match b.build() {
        Err(LoadError::MalformedConfig(msg)) => assert!(msg.contains(expected), "{msg}"),
        other => panic!("{expected}: {other:?}"),
    };
    // Feature roles must be declared: an undeclared feature would be constant.
    reject(WalkerConfig::builder(2).max_group_width(1), "varying(..)");
    reject(
        WalkerConfig::builder(2).max_group_width(1).increasing([0]),
        "varying(..)",
    );
    reject(WalkerConfig::builder(2).varying([0]), "max_group_width");
    reject(builder(2).varying([0, 0]), "duplicate index 0");
    reject(builder(2).varying([2]), "index 2 >= n_features 2");
    reject(builder(2).increasing([0, 0]), "duplicate index 0");
    reject(builder(2).decreasing([5]), "index 5 >= n_features 2");
    reject(
        builder(2).increasing([0]).decreasing([1, 0]),
        "feature 0 is both increasing and decreasing",
    );
    assert!(
        WalkerConfig::from_json(
            br#"{"n_features":2,"max_group_width":4,"varying_features":[0],"mono_inc_features":[1],"mono_dec_features":[1]}"#
        )
        .is_err()
    );
    // Later calls to a setter replace earlier ones.
    let replaced = builder(2).varying([0]).varying([1]).build().unwrap();
    assert!(!replaced.is_varying(0) && replaced.is_varying(1));
    let mut value = model_json();
    value["num_feature"] = 64.into();
    value["trees"][0]["nodes"][0]["split_feature_id"] = 63.into();
    let cfg = WalkerConfig::builder(64)
        .max_group_width(128)
        .varying([63])
        .build()
        .unwrap();
    let forest = Forest::from_bytes(
        &simd_json::to_vec(&value).unwrap(),
        ModelFormat::TreeliteJson,
        cfg,
        &LoadOptions::default(),
    )
    .unwrap();
    let mut result = vec![0.0; 128];
    forest
        .predictor()
        .predict_group(&vec![0.0; 128 * 64], &mut result);
}

#[test]
fn rejects_unsupported_or_malformed_json_metadata() {
    for (key, value) in [
        ("num_target", Value::from(2)),
        ("num_feature", 65.into()),
        ("task_type", "kMultiClf".into()),
        ("postprocessor", "not_sigmoid".into()),
        ("sigmoid_alpha", 0.into()),
        ("sigmoid_alpha", (-1).into()),
        ("leaf_output_type", "float32".into()),
        ("threshold_type", "uint32".into()),
        ("average_tree_output", 1.into()),
        ("num_opt_field_per_model", 1.into()),
    ] {
        let mut v = model_json();
        v.as_object_mut().unwrap().insert(key.into(), value);
        assert!(parse_json(&v).is_err(), "accepted {key}");
    }
    for key in [
        "num_feature",
        "num_target",
        "postprocessor",
        "base_scores",
        "sigmoid_alpha",
        "ratio_c",
        "attributes",
        "average_tree_output",
        "leaf_output_type",
        "threshold_type",
        "target_id",
        "class_id",
    ] {
        let mut v = model_json();
        v.as_object_mut().unwrap().remove(key);
        assert!(parse_json(&v).is_err(), "accepted missing {key}");
    }
    for key in [
        "base_scores",
        "num_class",
        "leaf_vector_shape",
        "target_id",
        "class_id",
        "trees",
    ] {
        let mut v = model_json();
        v[key] = Value::Array(Box::default());
        assert!(parse_json(&v).is_err(), "accepted empty {key}");
    }
    for key in ["target_id", "class_id"] {
        let mut v = model_json();
        v[key][1] = 99.into(); // validate beyond first entry
        assert!(parse_json(&v).is_err());
        v[key][1] = (-2).into();
        assert!(parse_json(&v).is_err());
        v[key][1] = (-1).into();
        assert!(parse_json(&v).is_err()); // Wildcards require vector leaves in GTIL.
    }
}

#[test]
fn rejects_bad_json_nodes_and_topology() {
    for (key, value) in [
        ("threshold", Value::from(1)),
        ("comparison_op", "<=".into()),
    ] {
        let mut v = simd_json::to_owned_value(&mut bytes("categories_left.json")).unwrap();
        v["trees"][0]["nodes"][0]
            .as_object_mut()
            .unwrap()
            .insert(key.into(), value);
        assert!(parse_json(&v).is_err(), "accepted categorical {key}");
    }
    for (key, val) in [
        ("node_type", Value::from("unknown")),
        ("split_feature_id", 65536.into()),
        ("comparison_op", ">".into()),
        ("threshold", Value::from(())),
        ("left_child", 0.into()),
        ("right_child", 1.into()),
        ("left_child", 999.into()),
        ("default_left", Value::from(())),
        ("category_list", Value::Array(Box::new(vec![1.into()]))),
        ("category_list_right_child", false.into()),
    ] {
        let mut v = model_json();
        v["trees"][0]["nodes"][0]
            .as_object_mut()
            .unwrap()
            .insert(key.into(), val);
        assert!(parse_json(&v).is_err(), "accepted {key}");
    }
    let mut v = model_json();
    v["trees"][0]["nodes"][1]["node_id"] = 0.into();
    assert!(parse_json(&v).is_err());
    let mut v = model_json();
    v["trees"][0]
        .as_object_mut()
        .unwrap()
        .insert("root_id".into(), 999.into());
    assert!(parse_json(&v).is_err());
    let mut v = model_json();
    v["trees"][0]
        .as_object_mut()
        .unwrap()
        .insert("root_id".into(), 1.into());
    assert!(parse_json(&v).is_err());
    let mut v = model_json();
    v["trees"][0]["nodes"][1]["leaf_value"] = Value::Array(Box::new(vec![1.into()]));
    assert!(matches!(parse_json(&v), Err(LoadError::Unsupported(_))));
    let mut v = model_json();
    v["trees"][0]["nodes"][1]
        .as_object_mut()
        .unwrap()
        .insert("left_child".into(), 2.into());
    assert!(parse_json(&v).is_err());
    let mut v = model_json();
    v["trees"][0]["num_nodes"] = 99.into();
    assert!(parse_json(&v).is_err());
    let mut v = model_json();
    v["threshold_type"] = "float32".into();
    v["leaf_output_type"] = "float32".into();
    assert!(parse_json(&v).is_err()); // <= unsupported
    let bad = String::from_utf8(bytes("sigmoid_f64.json"))
        .unwrap()
        .replace("\"threshold\": 1.0", "\"threshold\": ");
    assert!(
        Forest::from_bytes(
            bad.as_bytes(),
            ModelFormat::TreeliteJson,
            config(128),
            &LoadOptions::default()
        )
        .is_err()
    );
    // Any u32 category ID loads and routes like the full walk.
    let mut v = simd_json::to_owned_value(&mut bytes("categories_left.json")).unwrap();
    v["trees"][0]["nodes"][0]["category_list"] =
        Value::Array(Box::new(vec![(u32::MAX - 1).into(), u32::MAX.into()]));
    let forest = parse_json(&v).unwrap();
    let rows: Vec<f64> = [
        4_294_967_295.0,
        4_294_967_295.9,
        4_294_967_294.0,
        4_294_967_296.0,
    ]
    .iter()
    // Feature 1 is constant, so the same in every row of the group.
    .flat_map(|&x| [x, 0.0])
    .collect();
    let (mut out, mut reference) = (vec![0.0; 4], vec![0.0; 4]);
    forest.predictor().predict_group(&rows, &mut out);
    forest.predict_full_walk(&rows, &mut reference);
    assert_eq!(out, reference);
}

/// A tree whose splits share children is malformed in every build. Below the root,
/// both nodes of each of 31 pairs split to the next pair, the last pair leaves, so
/// subtree sizes double at each pair to `u32::MAX` at the root's children, and their
/// positions pass it before the check of the children's parents fails the tree.
#[test]
fn shared_children_are_malformed() {
    let mut v = model_json();
    let (split, leaf) = (
        v["trees"][0]["nodes"][0].clone(),
        v["trees"][0]["nodes"][1].clone(),
    );
    let nodes: Vec<Value> = (0..65u64)
        .map(|i| {
            let mut node = if i < 63 { split.clone() } else { leaf.clone() };
            node["node_id"] = i.into();
            if i < 63 {
                let left = if i == 0 { 1 } else { 2 * i.div_ceil(2) + 1 };
                node["left_child"] = left.into();
                node["right_child"] = (left + 1).into();
            }
            node
        })
        .collect();
    v["trees"][0]["nodes"] = Value::Array(Box::new(nodes));
    v["trees"][0]["num_nodes"] = 65.into();
    let error = parse_json(&v).unwrap_err();
    assert!(
        matches!(&error, LoadError::MalformedModel(m) if m.contains("shared child")),
        "{error}"
    );
}

// Offset map for mutating *real Treelite-generated* checkpoints. Not a serializer.
fn binary_fields(data: &[u8]) -> std::collections::BTreeMap<String, usize> {
    fn arr(
        data: &[u8],
        fields: &mut std::collections::BTreeMap<String, usize>,
        pos: &mut usize,
        key: &str,
        size: usize,
    ) {
        fields.insert(format!("{key}.len"), *pos);
        let n = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap()) as usize;
        *pos += 8;
        fields.insert(key.to_owned(), *pos);
        *pos += n * size;
    }
    let mut fields = std::collections::BTreeMap::new();
    let mut pos = 0;
    let mut scalar = |key: &str, size: usize| {
        fields.insert(key.to_owned(), pos);
        pos += size;
    };
    for (key, size) in [
        ("major_ver", 4),
        ("minor_ver", 4),
        ("patch_ver", 4),
        ("threshold_type", 1),
        ("leaf_output_type", 1),
        ("num_tree", 8),
        ("num_feature", 4),
        ("task_type", 1),
        ("average_tree_output", 1),
        ("num_target", 4),
    ] {
        scalar(key, size);
    }
    for (key, size) in [
        ("num_class", 4),
        ("leaf_vector_shape", 4),
        ("target_id", 4),
        ("class_id", 4),
        ("postprocessor", 1),
    ] {
        arr(data, &mut fields, &mut pos, key, size);
    }
    fields.insert("sigmoid_alpha".into(), pos);
    pos += 8; // also ratio_c
    arr(data, &mut fields, &mut pos, "base_scores", 8);
    arr(data, &mut fields, &mut pos, "attributes", 1);
    fields.insert("num_opt_field_per_model".into(), pos);
    pos += 4;
    fields.insert("num_nodes".into(), pos);
    pos += 4;
    fields.insert("has_categorical_split".into(), pos);
    pos += 1;
    for (key, size) in [
        ("node_type", 1),
        ("cleft", 4),
        ("cright", 4),
        ("split_index", 4),
        ("default_left", 1),
        ("leaf_value", 8),
        ("threshold", 8),
        ("cmp", 1),
        ("category_list_right_child", 1),
        ("leaf_vector", 8),
        ("leaf_vector_begin", 8),
        ("leaf_vector_end", 8),
        ("category_list", 4),
        ("category_list_begin", 8),
        ("category_list_end", 8),
        ("data_count", 8),
        ("data_count_present", 1),
        ("sum_hess", 8),
        ("sum_hess_present", 1),
        ("gain", 8),
        ("gain_present", 1),
    ] {
        arr(data, &mut fields, &mut pos, key, size);
    }
    fields.insert("num_opt_field_per_tree".into(), pos);
    pos += 4;
    fields.insert("num_opt_field_per_node".into(), pos);
    fields
}
fn binary_result(b: &[u8]) -> Result<Forest, LoadError> {
    Forest::from_bytes(
        b,
        ModelFormat::TreeliteBinaryV4,
        config(128),
        &LoadOptions::default(),
    )
}
#[test]
fn binary_truncation_lengths_extensions_metadata_and_nodes() {
    let original = bytes("sigmoid_f64.bin");
    for end in 0..original.len() {
        assert!(
            binary_result(&original[..end]).is_err(),
            "accepted truncation {end}"
        );
    }
    let fields = binary_fields(&original);
    let changes = [
        ("major_ver", 5i32.to_le_bytes().to_vec()),
        ("minor_ver", 8i32.to_le_bytes().to_vec()),
        ("leaf_output_type", vec![2]),
        ("num_tree", u64::MAX.to_le_bytes().to_vec()),
        ("task_type", vec![2]),
        ("average_tree_output", vec![2]),
        ("num_target", 2i32.to_le_bytes().to_vec()),
        ("target_id", 2i32.to_le_bytes().to_vec()),
        ("target_id", (-1i32).to_le_bytes().to_vec()),
        ("class_id", (-2i32).to_le_bytes().to_vec()),
        ("class_id", (-1i32).to_le_bytes().to_vec()),
        ("num_feature", 65i32.to_le_bytes().to_vec()),
        ("sigmoid_alpha", f32::NAN.to_le_bytes().to_vec()),
        ("base_scores", f64::INFINITY.to_le_bytes().to_vec()),
        ("num_opt_field_per_model", 1i32.to_le_bytes().to_vec()),
        ("num_opt_field_per_tree", 1i32.to_le_bytes().to_vec()),
        ("num_opt_field_per_node", 1i32.to_le_bytes().to_vec()),
        ("num_nodes", i32::MAX.to_le_bytes().to_vec()),
        ("node_type", vec![3]),
        ("cleft", 0i32.to_le_bytes().to_vec()),
        ("cright", 1i32.to_le_bytes().to_vec()),
        ("split_index", 65536i32.to_le_bytes().to_vec()),
        ("default_left", vec![2]),
        ("cmp", vec![1]),
        ("threshold", f64::NAN.to_le_bytes().to_vec()),
        ("category_list_begin", 1u64.to_le_bytes().to_vec()),
        ("leaf_vector.len", 1u64.to_le_bytes().to_vec()),
    ];
    for (name, change) in changes {
        let mut b = original.clone();
        let start = fields[name];
        b[start..start + change.len()].copy_from_slice(&change);
        assert!(binary_result(&b).is_err(), "accepted {name}");
    }
    for (key, &start) in &fields {
        if key
            .rsplit_once('.')
            .is_some_and(|(_, suffix)| suffix == "len")
        {
            let mut b = original.clone();
            b[start..start + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            assert!(binary_result(&b).is_err(), "accepted length {key}");
        }
    }
    let mut b = original.clone();
    let start = fields["leaf_value"] + 8;
    b[start..start + 8].copy_from_slice(&f64::INFINITY.to_le_bytes());
    assert!(binary_result(&b).is_err());
    let mut b = original.clone();
    let start = fields["threshold"];
    b[start..start + 8].copy_from_slice(&f64::NEG_INFINITY.to_le_bytes());
    b[fields["cmp"]] = 2;
    assert!(matches!(binary_result(&b), Err(LoadError::Unsupported(_))));
    let mut b = original.clone();
    b.push(0);
    assert!(binary_result(&b).is_err());
    // Deterministic mutation smoke test: accepted mutations must still predict safely.
    let mut seed = 123u64;
    for _ in 0..2000 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let mut b = original.clone();
        b[(seed as usize) % original.len()] ^= (seed >> 32) as u8;
        if let Ok(f) = binary_result(&b) {
            f.predictor().predict_group(&[0.0; 4], &mut [0.0; 2]);
        }
    }
}

/// Both formats validate only the node statistic they take as the training weight,
/// the data count if present, else the hessian sum, with the same error; gain is
/// not read.
#[test]
fn only_the_statistic_taken_as_the_weight_is_validated() {
    let forest_json = || simd_json::to_owned_value(&mut bytes("random_forest.json")).unwrap();
    let mut bin = bytes("random_forest.bin");
    let fields = binary_fields(&bin);
    let mut write = |field: &str, value: f64| {
        bin[fields[field]..][..8].copy_from_slice(&value.to_le_bytes());
    };
    // Gain, and a hessian sum beside a data count, are not taken.
    let mut v = forest_json();
    let root = v["trees"][0]["nodes"][0].as_object_mut().unwrap();
    root.insert("gain".into(), "not a number".into());
    root.insert("sum_hess".into(), (-1.0).into());
    assert!(parse_json(&v).is_ok());
    write("gain", f64::NAN);
    write("sum_hess", -1.0);
    assert!(binary_result(&bin).is_ok());
    // Without the data count, the hessian sum is.
    v["trees"][0]["nodes"][0]
        .as_object_mut()
        .unwrap()
        .remove("data_count");
    bin[fields["data_count_present"]] = 0;
    let json = parse_json(&v).unwrap_err();
    assert!(matches!(json, LoadError::MalformedModel(_)), "{json}");
    assert_eq!(
        json.to_string(),
        binary_result(&bin).unwrap_err().to_string()
    );
}

#[test]
fn real_unsupported_exports_return_capability_errors() {
    for name in [
        "reject_multiclass",
        "reject_multitarget",
        "reject_vector",
        "reject_postprocessor",
    ] {
        for (ext, format) in [
            ("bin", ModelFormat::TreeliteBinaryV4),
            ("json", ModelFormat::TreeliteJson),
        ] {
            assert!(
                matches!(
                    load(&format!("{name}.{ext}"), format, 128),
                    Err(LoadError::Unsupported(_))
                ),
                "{name}.{ext}"
            );
        }
    }
}

#[test]
fn deep_trees_load_and_json_nesting_is_bounded() {
    // A chain of 300 splits, past the old 256-edge depth limit.
    let mut model = model_json();
    let split = model["trees"][0]["nodes"][0].clone();
    let leaf = model["trees"][0]["nodes"][1].clone();
    let depth = 300usize;
    let mut nodes = Vec::new();
    for i in 0..depth {
        let mut n = split.clone();
        n["node_id"] = (i as i64).into();
        n["threshold"] = (i as f64).into();
        n["left_child"] = (if i + 1 == depth { 2 * depth } else { i + 1 } as i64).into();
        n["right_child"] = ((depth + i) as i64).into();
        nodes.push(n);
    }
    for i in depth..=2 * depth {
        let mut n = leaf.clone();
        n["node_id"] = (i as i64).into();
        n["leaf_value"] = (i as f64).into();
        nodes.push(n);
    }
    model["trees"][0]["num_nodes"] = (nodes.len() as i64).into();
    model["trees"][0]["nodes"] = Value::Array(Box::new(nodes));
    let forest = parse_json(&model).unwrap();
    let feature = split["split_feature_id"].as_u64().unwrap() as usize;
    let rows: Vec<f64> = (0..128)
        .flat_map(|r: i32| {
            let mut row = [0.5; 2];
            row[feature] = f64::from(r).mul_add(2.5, -10.0);
            row
        })
        .collect();
    let (mut out, mut reference) = (vec![0.0; 128], vec![0.0; 128]);
    forest.predictor().predict_group(&rows, &mut out);
    forest.predict_full_walk(&rows, &mut reference);
    assert_eq!(out, reference);

    let nested = format!("{}0{}", "[".repeat(1000), "]".repeat(1000));
    assert!(matches!(
        Forest::from_bytes(
            nested.as_bytes(),
            ModelFormat::TreeliteJson,
            config(128),
            &LoadOptions::default()
        ),
        Err(LoadError::Limit(_))
    ));
    assert!(WalkerConfig::from_json(nested.as_bytes()).is_err());
}

#[test]
fn input_caps_are_options() {
    let json = bytes("categories_left.json");
    let bin = bytes("categories_left.bin");
    let with = |options: LoadOptions, model: &[u8], format| {
        Forest::from_bytes(model, format, config(128), &options)
    };
    let limit = |options: LoadOptions, model: &[u8], format| {
        matches!(with(options, model, format), Err(LoadError::Limit(_)))
    };
    let defaults = LoadOptions::default();
    let (json_format, binary_format) = (ModelFormat::TreeliteJson, ModelFormat::TreeliteBinaryV4);
    assert!(
        with(defaults, &json, json_format).is_ok() && with(defaults, &bin, binary_format).is_ok()
    );
    let n = json.len() as u64;
    assert!(limit(
        LoadOptions {
            max_json_bytes: n - 1,
            ..defaults
        },
        &json,
        json_format
    ));
    assert!(
        with(
            LoadOptions {
                max_json_bytes: n,
                ..defaults
            },
            &json,
            json_format
        )
        .is_ok()
    );
    assert!(limit(
        LoadOptions {
            max_json_nesting: 2,
            ..defaults
        },
        &json,
        json_format
    ));
    let n = bin.len() as u64;
    assert!(limit(
        LoadOptions {
            max_binary_bytes: n - 1,
            ..defaults
        },
        &bin,
        binary_format
    ));
    assert!(
        with(
            LoadOptions {
                max_binary_bytes: n,
                ..defaults
            },
            &bin,
            binary_format
        )
        .is_ok()
    );
    assert!(limit(
        LoadOptions {
            max_binary_array_bytes: 8,
            ..defaults
        },
        &bin,
        binary_format
    ));
    // A split on 41 categories with missing sent left takes, in its one chain, a
    // default rank, the bounds of its 43 codes' exceptions (the categories, no
    // category and missing), 44 of 4 bytes, and 42 exceptions of 6 bytes: 432 bytes.
    let mut v = simd_json::to_owned_value(&mut json.clone()).unwrap();
    v["trees"][0]["nodes"][0]["category_list"] =
        Value::Array(Box::new((0..=40).map(Value::from).collect()));
    let pooled = simd_json::to_vec(&v).unwrap();
    assert!(with(defaults, &pooled, json_format).is_ok());
    let capped = LoadOptions {
        max_rank_table_bytes: 4 + 4 * 44 + 6 * 42 - 1,
        ..defaults
    };
    assert!(limit(capped, &pooled, json_format));
    assert!(with(capped, &json, json_format).is_ok());
    // A configuration past 64 KiB loads once its cap is raised.
    let list: Vec<String> = (0..20_000).map(|f| f.to_string()).collect();
    let config = format!(
        r#"{{"n_features":20001,"max_group_width":4,"varying_features":[{}],"mono_inc_features":[],"mono_dec_features":[]}}"#,
        list.join(",")
    );
    assert!(config.len() > 64 << 10);
    assert!(matches!(
        WalkerConfig::from_json(config.as_bytes()),
        Err(LoadError::Limit(_))
    ));
    let raised = LoadOptions {
        max_config_bytes: 1 << 20,
        ..defaults
    };
    let c = WalkerConfig::from_json_with(config.as_bytes(), &raised).unwrap();
    assert!(c.is_varying(19_999) && !c.is_varying(20_000));
    // A configuration nested past its cap is a Limit, as a model is.
    let config = br#"{"n_features":2,"max_group_width":4,"varying_features":[0],"mono_inc_features":[],"mono_dec_features":[]}"#;
    let flat = LoadOptions {
        max_json_nesting: 1,
        ..defaults
    };
    assert!(WalkerConfig::from_json_with(config, &defaults).is_ok());
    match WalkerConfig::from_json_with(config, &flat) {
        Err(LoadError::Limit(msg)) => assert!(msg.starts_with("JSON nesting exceeds 1"), "{msg}"),
        other => panic!("{other:?}"),
    }
}

/// The deep decoded comparison covers every fixture; one fixture suffices to
/// check format dispatch through paths, bytes and readers into prediction.
#[test]
fn lightgbm_format_paths_predict_same_bits() {
    let name = "lightgbm/category_words.txt";
    let text = bytes(name);
    for forest in [
        Forest::load(fixtures::path(name), fixtures::path("walker_config.json")),
        load(name, ModelFormat::LightGbmText, 128),
        Forest::from_reader(
            Cursor::new(&text),
            ModelFormat::LightGbmText,
            config(128),
            &LoadOptions::default(),
        ),
        load(
            "lightgbm/category_words.bin",
            ModelFormat::TreeliteBinaryV4,
            128,
        ),
    ] {
        let mut output = [0.0];
        forest
            .unwrap()
            .predictor()
            .predict_group(&[f64::NAN, 64.5], &mut output);
        assert_eq!(output[0].to_bits(), 4.0f64.to_bits(), "{name}");
    }
}

#[test]
fn lightgbm_rejects_unsupported_malformed_and_capped_inputs() {
    let original = String::from_utf8(bytes("lightgbm/missing_types.txt")).unwrap();
    let parse = |text: &str, options: &LoadOptions| {
        Forest::from_bytes(
            text.as_bytes(),
            ModelFormat::LightGbmText,
            config(128),
            options,
        )
    };
    let defaults = LoadOptions::default();
    for (old, new) in [
        ("objective=regression", "objective=multiclass num_class:2"),
        (
            "objective=regression",
            "objective=multiclassova num_class:2 sigmoid:1",
        ),
        ("objective=regression", "objective=regression sqrt"),
        ("objective=regression", "objective=poisson"),
        ("objective=regression", "objective=gamma"),
        ("objective=regression", "objective=tweedie"),
        ("objective=regression", "objective=cross_entropy_lambda"),
        ("objective=regression", "objective=unknown"),
        ("objective=regression", "objective=binary sigmoid:0"),
        ("objective=regression", "objective=binary sigmoid:1e40"),
        ("objective=regression", "objective=binary sigmoid:1e-50"),
        ("num_class=1", "num_class=2"),
        ("num_tree_per_iteration=1", "num_tree_per_iteration=2"),
        ("num_cat=0", "num_cat=0\nis_linear=1"),
    ] {
        assert!(
            matches!(
                parse(&original.replace(old, new), &defaults),
                Err(LoadError::Unsupported(_))
            ),
            "{new}"
        );
    }
    for (old, new) in [
        ("num_leaves=4", "num_leaves=0"),
        ("num_cat=0", "num_cat=-1"),
        ("num_cat=0", "num_cat=0\nnum_cat=0"),
        ("threshold=0.5 -0.5 1", "threshold=garbage"),
        ("left_child=1 -1 -3", "left_child=999 -1 -3"),
        ("left_child=1 -1 -3", "left_child=-2147483648 -1 -3"),
        ("left_child=1 -1 -3", "left_child=0 -1 -3"),
        ("left_child=1 -1 -3", "left_child=2 -1 -3"),
        ("split_feature=0 1 0", "split_feature=0 2 0"),
        ("internal_count=31 7 24", "internal_count=-1 7 24"),
        ("decision_type=0 2 4\n", ""),
        ("leaf_count=0 7 11 13\n", ""),
        ("internal_count=31 7 24\n", ""),
        ("objective=regression", "objective=binary"),
        ("objective=regression", "objective="),
        ("num_class=1", "not a field"),
    ] {
        assert!(
            matches!(
                parse(&original.replace(old, new), &defaults),
                Err(LoadError::MalformedModel(_))
            ),
            "{new}"
        );
    }
    // Text cut anywhere before the end of `end of trees` fails to load, rather than
    // loading the trees before the cut.
    for name in [
        "binary",
        "categorical_trained",
        "category_words",
        "custom",
        "lambdarank",
        "missing_types",
        "rf",
        "single_leaf",
        "xentropy",
    ] {
        let text = bytes(&format!("lightgbm/{name}.txt"));
        let end = text
            .windows(b"end of trees".len())
            .position(|w| w == b"end of trees")
            .unwrap()
            + b"end of trees".len();
        let at = |cut| {
            Forest::from_bytes(
                &text[..cut],
                ModelFormat::LightGbmText,
                config(128),
                &defaults,
            )
        };
        assert!(at(end).is_ok(), "{name}");
        for cut in 0..end {
            assert!(at(cut).is_err(), "{name}: accepted truncation at {cut}");
        }
    }
    let n = original.len() as u64;
    assert!(
        parse(
            &original,
            &LoadOptions {
                max_json_bytes: n,
                ..defaults
            }
        )
        .is_ok()
    );
    assert!(matches!(
        parse(
            &original,
            &LoadOptions {
                max_json_bytes: n - 1,
                ..defaults
            }
        ),
        Err(LoadError::Limit(_))
    ));
    assert!(matches!(
        parse(
            &original,
            &LoadOptions {
                max_binary_array_bytes: 8,
                ..defaults
            }
        ),
        Err(LoadError::Limit(_))
    ));
    // The lines after the trees are not decoded, but count against the cap and must
    // be UTF-8, as the trees' lines.
    let tailed = format!("{original}\nparameters:\n[boosting: gbdt]\n\nend of parameters\n");
    let n = tailed.len() as u64;
    let capped = |max_json_bytes| LoadOptions {
        max_json_bytes,
        ..defaults
    };
    assert!(parse(&tailed, &capped(n)).is_ok());
    assert!(matches!(
        parse(&tailed, &capped(n - 1)),
        Err(LoadError::Limit(_))
    ));
    let mut invalid = tailed.into_bytes();
    invalid.extend_from_slice(b"pandas_categorical:\xff\n");
    assert!(matches!(
        Forest::from_bytes(&invalid, ModelFormat::LightGbmText, config(128), &defaults),
        Err(LoadError::MalformedModel(_))
    ));
    // An invalid byte in a tree is reported where it is in the input, with the tree,
    // from memory and from a reader.
    let at = original.find("Tree=1\n").unwrap() + "Tree=1\nnum".len();
    let mut invalid = original.into_bytes();
    invalid[at] = 0xff;
    let expected = format!("tree 1: LightGBM text: invalid UTF-8 at byte offset {at}");
    for result in [
        Forest::from_bytes(&invalid, ModelFormat::LightGbmText, config(128), &defaults),
        Forest::from_reader(
            invalid.as_slice(),
            ModelFormat::LightGbmText,
            config(128),
            &defaults,
        ),
    ] {
        let Err(LoadError::MalformedModel(message)) = result else {
            panic!("expected a malformed model");
        };
        assert_eq!(message, expected);
    }
    let cat = String::from_utf8(bytes("lightgbm/category_words.txt")).unwrap();
    for (old, new) in [
        ("cat_boundaries=0 3 7", "cat_boundaries=0 7 3"),
        ("threshold=0 1", "threshold=0 2"),
        ("threshold=0 1", "threshold=0 NaN"),
        ("threshold=0 1", "threshold=0 0"),
    ] {
        assert!(
            matches!(
                parse(&cat.replace(old, new), &defaults),
                Err(LoadError::MalformedModel(_))
            ),
            "{new}"
        );
    }
    // Words with every bit set expand eleven bytes into 32 categories: four such
    // trees exceed half the text cap together, though each is within it.
    let dense = cat.replace(
        "cat_threshold=2147483650 2147483905 2147483649 1 4 2 8",
        &format!("cat_threshold={}", ["4294967295"; 7].join(" ")),
    );
    let (head, tree) = dense.split_once("Tree=0").unwrap();
    let tree = tree.trim_end().strip_suffix("end of trees").unwrap();
    let trees = (0..4)
        .map(|i| format!("Tree={i}{tree}"))
        .collect::<Vec<_>>();
    let four = format!("{head}{}end of trees\n", trees.concat());
    let entries = 4 * 7 * 32;
    assert!(four.len() < 2 * entries);
    let options = |max_json_bytes| LoadOptions {
        max_json_bytes: max_json_bytes as u64,
        ..defaults
    };
    assert!(parse(&four, &options(2 * entries)).is_ok());
    assert!(matches!(
        parse(&four, &options(2 * entries - 1)),
        Err(LoadError::Limit(m)) if m.contains("categories")
    ));
}

#[test]
fn calibrated_loads_preserve_predictions_and_flip_drifted_splits() {
    let opts = LoadOptions::default();
    let cal_empty = Calibration::new(&[]);
    assert!(cal_empty.rows().is_empty());
    assert!(format!("{cal_empty:?}").contains("Calibration"));

    // Non-multiple row lengths fail before reading the model, across all three loaders.
    let bad_cal = Calibration::new(&[1.0, 2.0, 3.0]);
    assert!(matches!(
        Forest::load_calibrated(
            fixtures::path("sigmoid_f64.bin"),
            fixtures::path("walker_config.json"),
            bad_cal,
            &opts,
        ),
        Err(LoadError::MalformedConfig(m)) if m.contains("calibration input length 3")
    ));
    assert!(matches!(
        Forest::from_bytes_calibrated(
            &bytes("sigmoid_f64.bin"),
            ModelFormat::TreeliteBinaryV4,
            config(128),
            bad_cal,
            &opts,
        ),
        Err(LoadError::MalformedConfig(_))
    ));
    assert!(matches!(
        Forest::from_reader_calibrated(
            Cursor::new(bytes("sigmoid_f64.bin")),
            ModelFormat::TreeliteBinaryV4,
            config(128),
            bad_cal,
            &opts,
        ),
        Err(LoadError::MalformedConfig(_))
    ));

    // Across binary (F64, F32, categorical), JSON and native LightGBM text, empty
    // calibration leaves nodes unchanged and non-empty calibration preserves every
    // prediction bit for bit.
    let data = values("data.bin");
    let n = data.len() / 2;
    let sample = Calibration::new(&data[..64 * 2]);
    for (name, format) in [
        ("sigmoid_f64.bin", ModelFormat::TreeliteBinaryV4),
        ("sigmoid_f32.bin", ModelFormat::TreeliteBinaryV4),
        ("categories_left.bin", ModelFormat::TreeliteBinaryV4),
        ("categories_right.bin", ModelFormat::TreeliteBinaryV4),
        ("sigmoid_f64.json", ModelFormat::TreeliteJson),
        ("lightgbm/binary.txt", ModelFormat::LightGbmText),
        (
            "lightgbm/categorical_trained.txt",
            ModelFormat::LightGbmText,
        ),
        ("lightgbm/category_words.txt", ModelFormat::LightGbmText),
        ("lightgbm/single_leaf.txt", ModelFormat::LightGbmText),
    ] {
        let raw = bytes(name);
        let base = Forest::from_bytes(&raw, format, config(128), &opts).unwrap();
        let empty =
            Forest::from_bytes_calibrated(&raw, format, config(128), cal_empty, &opts).unwrap();
        for (a, b) in base.nodes().iter().zip(empty.nodes()) {
            assert_eq!(a.flags, b.flags, "{name} empty flags");
            assert_eq!(a.heavy, b.heavy, "{name} empty heavy");
            assert_eq!(a.skip, b.skip, "{name} empty skip");
        }
        let cal_mem =
            Forest::from_bytes_calibrated(&raw, format, config(128), sample, &opts).unwrap();
        let cal_rdr =
            Forest::from_reader_calibrated(Cursor::new(&raw), format, config(128), sample, &opts)
                .unwrap();
        let (mut want, mut got_mem, mut got_rdr) =
            (vec![0.0; n], vec![f64::NAN; n], vec![f64::NAN; n]);
        predict_blocks(&base, &data, 32, &mut want);
        predict_blocks(&cal_mem, &data, 32, &mut got_mem);
        predict_blocks(&cal_rdr, &data, 32, &mut got_rdr);
        assert_eq!(bits(&got_mem), bits(&want), "{name} from_bytes_calibrated");
        assert_eq!(bits(&got_rdr), bits(&want), "{name} from_reader_calibrated");
    }
    let file_cal = Forest::load_calibrated(
        fixtures::path("sigmoid_f64.bin"),
        fixtures::path("walker_config.json"),
        sample,
        &opts,
    )
    .unwrap();
    let file_base = Forest::load_with(
        fixtures::path("sigmoid_f64.bin"),
        fixtures::path("walker_config.json"),
        &opts,
    )
    .unwrap();
    let (mut want, mut got) = (vec![0.0; n], vec![f64::NAN; n]);
    predict_blocks(&file_base, &data, 32, &mut want);
    predict_blocks(&file_cal, &data, 32, &mut got);
    assert_eq!(bits(&got), bits(&want), "load_calibrated");

    // Drift test: training weights send 90% left at the root (f0 <= 100), right at the
    // left child (10 vs 890) and left at the right child (90 vs 10). Calibration rows
    // all have f0 = 200 and f1 = 5: the root and the visited right child both flip to
    // right-heavy, while the unvisited left child keeps its training right-heavy order.
    let json = br#"{"threshold_type":"float64","leaf_output_type":"float64","num_feature":2,"task_type":"kRegressor","average_tree_output":false,"num_target":1,"num_class":[1],"leaf_vector_shape":[1,1],"target_id":[0],"class_id":[0],"postprocessor":"identity","sigmoid_alpha":1.0,"ratio_c":1.0,"base_scores":[0.0],"attributes":"{}","trees":[{"num_nodes":7,"has_categorical_split":false,"nodes":[{"node_id":0,"split_feature_id":0,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":100.0,"left_child":1,"right_child":2,"data_count":1000},{"node_id":1,"split_feature_id":1,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":0.0,"left_child":3,"right_child":4,"data_count":900},{"node_id":2,"split_feature_id":1,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":0.0,"left_child":5,"right_child":6,"data_count":100},{"node_id":3,"leaf_value":1.0,"data_count":10},{"node_id":4,"leaf_value":2.0,"data_count":890},{"node_id":5,"leaf_value":3.0,"data_count":90},{"node_id":6,"leaf_value":4.0,"data_count":10}]}]}"#;
    let uncal = Forest::from_bytes(json, ModelFormat::TreeliteJson, config(8), &opts).unwrap();
    assert!(uncal.nodes()[0].heavy_is_left());
    assert!(!uncal.nodes()[1].heavy_is_left());
    assert!(uncal.nodes()[uncal.nodes()[0].skip as usize].heavy_is_left());

    let live_rows = [[200.0, 5.0]; 16];
    let cal = Forest::from_bytes_calibrated(
        json,
        ModelFormat::TreeliteJson,
        config(8),
        Calibration::new(live_rows.as_flattened()),
        &opts,
    )
    .unwrap();
    // Root and its fall-through child (the visited right subtree) both flipped to right-heavy.
    assert!(!cal.nodes()[0].heavy_is_left());
    assert!(!cal.nodes()[1].heavy_is_left());
    // Unvisited left subtree at root.skip preserved its training right-heavy choice (10 vs 890).
    let unvisited = cal.nodes()[0].skip as usize;
    assert!(!cal.nodes()[unvisited].heavy_is_left());
    assert_eq!(cal.nodes()[unvisited].heavy, uncal.nodes()[1].heavy);

    // Equal empirical visit counts (2 left, 2 right at root; 1 left, 1 right at each
    // child) break ties by training weights: root stays left-heavy (1000: 900 vs 100),
    // node 1 stays right-heavy (10 vs 890), and node 2 stays left-heavy (90 vs 10).
    let tie_rows = [50.0, -1.0, 50.0, 5.0, 200.0, -1.0, 200.0, 5.0];
    let tied = Forest::from_bytes_calibrated(
        json,
        ModelFormat::TreeliteJson,
        config(8),
        Calibration::new(&tie_rows),
        &opts,
    )
    .unwrap();
    assert!(tied.nodes()[0].heavy_is_left());
    assert_eq!(tied.nodes()[0].heavy, 32_768);
    assert!(!tied.nodes()[1].heavy_is_left());
    assert!(tied.nodes()[tied.nodes()[0].skip as usize].heavy_is_left());

    let probe = [50.0, -1.0, 50.0, 5.0, 200.0, -1.0, 200.0, 5.0];
    let (mut u_out, mut c_out) = ([0.0; 4], [0.0; 4]);
    uncal.predictor().predict_fixed(&probe, 1, &mut u_out);
    cal.predictor().predict_fixed(&probe, 1, &mut c_out);
    assert_eq!(u_out, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(bits(&c_out), bits(&u_out));
}

#[test]
fn load_pruned_removes_unreachable_subtrees_and_validates_bounds() {
    let opts = LoadOptions::default();

    for (lo, hi) in [(5.0, 4.0), (f64::NAN, 1.0), (0.0, f64::NAN)] {
        assert!(matches!(
            FeatureBound::non_nan(0, lo, hi),
            Err(LoadError::MalformedConfig(_))
        ));
    }
    let oob_feat = [FeatureBound::non_nan(2, 0.0, 10.0).unwrap()];
    assert!(matches!(
        Forest::from_bytes_pruned(
            &bytes("sigmoid_f64.bin"),
            ModelFormat::TreeliteBinaryV4,
            config(8),
            &oob_feat,
            None,
            &opts,
        ),
        Err(LoadError::MalformedConfig(m)) if m.contains("bound feature 2 >= n_features 2")
    ));
    let dup = [
        FeatureBound::non_nan(0, 0.0, 10.0).unwrap(),
        FeatureBound::non_nan(0, 1.0, 5.0).unwrap(),
    ];
    assert!(matches!(
        Forest::from_reader_pruned(
            Cursor::new(bytes("sigmoid_f64.bin")),
            ModelFormat::TreeliteBinaryV4,
            config(8),
            &dup,
            None,
            &opts,
        ),
        Err(LoadError::MalformedConfig(m)) if m.contains("duplicate bound on feature 0")
    ));
    let strict = [FeatureBound::non_nan(0, 10.0, 20.0).unwrap()];
    assert!(matches!(
        Forest::load_pruned(
            fixtures::path("sigmoid_f64.bin"),
            fixtures::path("walker_config.json"),
            &strict,
            Some(Calibration::new(&[5.0, 0.0])),
            &opts,
        ),
        Err(LoadError::MalformedConfig(m)) if m.contains("violates bound")
    ));
    assert!(matches!(
        Forest::from_bytes_pruned(
            &bytes("sigmoid_f64.bin"),
            ModelFormat::TreeliteBinaryV4,
            config(8),
            &strict,
            Some(Calibration::new(&[f64::NAN, 0.0])),
            &opts,
        ),
        Err(LoadError::MalformedConfig(m)) if m.contains("violates bound")
    ));

    let json = br#"{"threshold_type":"float64","leaf_output_type":"float64","num_feature":2,"task_type":"kRegressor","average_tree_output":false,"num_target":1,"num_class":[1],"leaf_vector_shape":[1,1],"target_id":[0],"class_id":[0],"postprocessor":"identity","sigmoid_alpha":1.0,"ratio_c":1.0,"base_scores":[0.0],"attributes":"{}","trees":[{"num_nodes":7,"has_categorical_split":false,"nodes":[{"node_id":0,"split_feature_id":0,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":100.0,"left_child":1,"right_child":2,"data_count":1000},{"node_id":1,"split_feature_id":0,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":50.0,"left_child":3,"right_child":4,"data_count":900},{"node_id":2,"split_feature_id":1,"default_left":false,"node_type":"numerical_test_node","comparison_op":"<=","threshold":0.0,"left_child":5,"right_child":6,"data_count":100},{"node_id":3,"leaf_value":1.0,"data_count":450},{"node_id":4,"leaf_value":2.0,"data_count":450},{"node_id":5,"leaf_value":3.0,"data_count":90},{"node_id":6,"leaf_value":4.0,"data_count":10}]}]}"#;
    let unpruned = Forest::from_bytes(json, ModelFormat::TreeliteJson, config(8), &opts).unwrap();
    assert!(unpruned.feature_bounds().is_empty());
    assert_eq!(unpruned.nodes().len(), 7);
    assert!(unpruned.layout_stats().varying_share > 0.0);

    // With allow_nan = true and default_left = true at node 0, NaN still goes left so
    // node 0 stays intact.
    let nan_bound = [FeatureBound::non_nan(0, 200.0, f64::INFINITY)
        .unwrap()
        .with_nan(true)];
    let with_nan = Forest::from_bytes_pruned(
        json,
        ModelFormat::TreeliteJson,
        config(8),
        &nan_bound,
        None,
        &opts,
    )
    .unwrap();
    assert_eq!(with_nan.feature_bounds(), &nan_bound);
    assert_eq!(with_nan.nodes().len(), 7);
    let nan_probe = [f64::NAN, 5.0, 250.0, 5.0];
    let (mut want_nan, mut got_nan) = ([0.0; 2], [0.0; 2]);
    unpruned
        .predictor()
        .predict_group(&nan_probe, &mut want_nan);
    with_nan.predictor().predict_group(&nan_probe, &mut got_nan);
    assert_eq!(bits(&got_nan), bits(&want_nan));

    // With allow_nan = false on f0 >= 200 and live PGO rows [250.0, 5.0]:
    // - node 0 and its 3-node left subtree vanish (7 -> 3 nodes, varying_share -> 0.0);
    // - the surviving root (f1 <= 0) flips from training left-heavy (90 vs 10) to live right-heavy.
    let f0_future = [FeatureBound::non_nan(0, 200.0, f64::INFINITY).unwrap()];
    let live_rows = [[250.0, 5.0]; 8];
    let pruned_pgo = Forest::from_bytes_pruned(
        json,
        ModelFormat::TreeliteJson,
        config(8),
        &f0_future,
        Some(Calibration::new(live_rows.as_flattened())),
        &opts,
    )
    .unwrap();
    assert_eq!(pruned_pgo.feature_bounds(), &f0_future);
    assert_eq!(pruned_pgo.nodes().len(), 3);
    assert_eq!(pruned_pgo.layout_stats().varying_share, 0.0);
    assert!(!pruned_pgo.nodes()[0].heavy_is_left());

    let valid_probe = [200.0, -1.0, 500.0, -1.0, 200.0, 5.0, 999.0, f64::NAN];
    let (mut u_out, mut p_out) = ([0.0; 4], [0.0; 4]);
    unpruned
        .predictor()
        .predict_fixed(&valid_probe, 1, &mut u_out);
    pruned_pgo
        .predictor()
        .predict_fixed(&valid_probe, 1, &mut p_out);
    assert_eq!(u_out, [3.0, 3.0, 4.0, 4.0]);
    assert_eq!(bits(&p_out), bits(&u_out));

    // Unsorted bounds are normalized by feature index; collapsing both features reduces
    // the entire tree to one leaf (4.0).
    let both_unsorted = [
        FeatureBound::non_nan(1, 1.0, f64::INFINITY)
            .unwrap()
            .with_nan(true),
        FeatureBound::non_nan(0, 200.0, f64::INFINITY).unwrap(),
    ];
    let single = Forest::from_bytes_pruned(
        json,
        ModelFormat::TreeliteJson,
        config(8),
        &both_unsorted,
        None,
        &opts,
    )
    .unwrap();
    assert_eq!(single.feature_bounds()[0].feature(), 0);
    assert_eq!(single.feature_bounds()[1].feature(), 1);
    assert_eq!(single.nodes().len(), 1);
    assert!(single.nodes()[0].is_leaf());
    assert_eq!(single.nodes()[0].value, 4.0);

    // Sibling-leaf collapse when surviving children are bit-identical leaves.
    let eq_leaves = br#"{"threshold_type":"float64","leaf_output_type":"float64","num_feature":2,"task_type":"kRegressor","average_tree_output":false,"num_target":1,"num_class":[1],"leaf_vector_shape":[1,1],"target_id":[0],"class_id":[0],"postprocessor":"identity","sigmoid_alpha":1.0,"ratio_c":1.0,"base_scores":[0.0],"attributes":"{}","trees":[{"num_nodes":3,"has_categorical_split":false,"nodes":[{"node_id":0,"split_feature_id":0,"default_left":true,"node_type":"numerical_test_node","comparison_op":"<=","threshold":10.0,"left_child":1,"right_child":2,"data_count":100},{"node_id":1,"leaf_value":2.5,"data_count":60},{"node_id":2,"leaf_value":2.5,"data_count":40}]}]}"#;
    let collapsed = Forest::from_bytes_pruned(
        eq_leaves,
        ModelFormat::TreeliteJson,
        config(8),
        &[FeatureBound::non_nan(1, -1.0, 1.0).unwrap()],
        None,
        &opts,
    )
    .unwrap();
    assert_eq!(collapsed.nodes().len(), 1);
    assert_eq!(collapsed.nodes()[0].value, 2.5);
}
