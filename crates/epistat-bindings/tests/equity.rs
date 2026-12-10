//! The equity call: its rows against the case-mix method run directly, the
//! default reference, and what it refuses.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use epistat_bindings::seed::slice_seed;
use epistat_bindings::{Kind, call};
use epistat_core::{Bootstrap, Seed};
use epistat_survival::engine::aalen_johansen::{CaseMixData, CaseMixOptions, case_mix};

/// 240 people over three regions and two condition groups, in two strata,
/// with event times that depend on the arm and the group.
fn people() -> RecordBatch {
    let regions = ["east", "north", "west"];
    let groups = ["heart", "lung"];
    let n_people: u32 = 240;
    let (mut time, mut event, mut exposed, mut family) = (vec![], vec![], vec![], vec![]);
    let (mut region, mut group, mut band) = (vec![], vec![], vec![]);
    for i in 0..n_people {
        let is_exposed = i % 3 == 0;
        let g = ((i / 3) % 2) as usize;
        let r = ((i / 6) % 3) as usize;
        let base = 2.0 + f64::from((i * 7) % 11) * 0.7;
        time.push(base - if is_exposed { 0.8 } else { 0.0 } - if g == 1 { 0.5 } else { 0.0 });
        event.push(i32::from(i % 4 != 1));
        exposed.push(is_exposed);
        family.push(i32::try_from(i / 2).unwrap());
        region.push(Some(regions[r]));
        group.push(is_exposed.then_some(groups[g]));
        band.push(if i % 5 < 2 { "low" } else { "high" });
    }
    let column = |values: ArrayRef| values;
    RecordBatch::try_from_iter(vec![
        ("time", column(Arc::new(Float64Array::from(time)))),
        ("event", column(Arc::new(Int32Array::from(event)))),
        ("exposed", column(Arc::new(BooleanArray::from(exposed)))),
        ("family", column(Arc::new(Int32Array::from(family)))),
        ("region", column(Arc::new(StringArray::from(region)))),
        ("condition", column(Arc::new(StringArray::from(group)))),
        ("band", column(Arc::new(StringArray::from(band)))),
    ])
    .unwrap()
}

const PARAMS: &str = "ages = [5.0, 3.0]\ncause = 1\nreplicates = 60\nseed = 3\nlevel = 0.95\n\
                      axis = \"region\"\nmix = \"condition\"\nmin_level_exposed = 10\n\
                      min_group_exposed = 3\nstratum = [\"band\"]\n";

fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<Float64Array>().unwrap();
    values.iter().collect()
}

fn texts(batch: &RecordBatch, name: &str) -> Vec<String> {
    let column = batch.column_by_name(name).unwrap();
    let values = column.as_any().downcast_ref::<StringArray>().unwrap();
    values.iter().map(|v| v.unwrap().to_owned()).collect()
}

#[test]
fn the_rows_are_the_case_mix_method_on_the_frame() {
    let params = format!("{PARAMS}reference = \"north\"\nslice = \"eq\"\n");
    let result = call("equity", &people(), &params).unwrap();
    let frame = people();
    let read = |name: &str| frame.column_by_name(name).unwrap().clone();
    let time: Vec<f64> = floats(&frame, "time").into_iter().flatten().collect();
    let status: Vec<i32> = read("event")
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .to_vec();
    let exposed: Vec<bool> = (0..frame.num_rows())
        .map(|r| {
            read("exposed")
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .value(r)
        })
        .collect();
    let code = |labels: &[&str], value: Option<&str>| {
        value.map(|v| u32::try_from(labels.iter().position(|l| *l == v).unwrap()).unwrap())
    };
    let region = read("region");
    let region = region.as_any().downcast_ref::<StringArray>().unwrap();
    let level: Vec<Option<u32>> = region
        .iter()
        .map(|v| code(&["east", "north", "west"], v))
        .collect();
    let condition = read("condition");
    let condition = condition.as_any().downcast_ref::<StringArray>().unwrap();
    let mix: Vec<Option<u32>> = condition
        .iter()
        .map(|v| code(&["heart", "lung"], v))
        .collect();
    let band = texts(&frame, "band");
    let stratum: Vec<u32> = band.iter().map(|b| u32::from(b == "low")).collect();
    let cluster: Vec<u32> = (0..frame.num_rows())
        .map(|i| u32::try_from(i / 2).unwrap())
        .collect();
    let direct = case_mix(
        &CaseMixData {
            time: &time,
            status: &status,
            exposed: &exposed,
            level: &level,
            mix: &mix,
            stratum: &stratum,
            cluster: &cluster,
        },
        &[5.0, 3.0],
        Bootstrap::new(60, Seed(slice_seed(3, "eq", 0))),
        &CaseMixOptions {
            reference: 1,
            cause: 1,
            min_level_exposed: 10,
            min_group_exposed: 3,
        },
    )
    .unwrap();
    assert_eq!(result.num_rows(), direct.rows().len());
    assert_eq!(texts(&result, "level")[..2], ["north", "north"]);
    assert_eq!(floats(&result, "age")[..2], [Some(3.0), Some(5.0)]);
    let gap = floats(&result, "gap");
    let difference = floats(&result, "difference");
    for (r, row) in direct.rows().iter().enumerate() {
        assert_eq!(difference[r], row.difference().point());
        assert_eq!(gap[r], row.gap().point());
    }
    assert_eq!(
        texts(&result, "status"),
        direct
            .rows()
            .iter()
            .map(|r| if r.level() == 1 {
                "reference"
            } else {
                "standardised"
            })
            .collect::<Vec<_>>()
    );
    let groups = result.column_by_name("mix_groups").unwrap();
    let groups = groups.as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(groups.value(0), i64::try_from(direct.n_groups()).unwrap());
}

#[test]
fn without_a_reference_the_first_level_with_exposed_people_is_it() {
    let result = call("equity", &people(), PARAMS).unwrap();
    assert!(texts(&result, "reference").iter().all(|r| r == "east"));
    let absent = call(
        "equity",
        &people(),
        &format!("{PARAMS}reference = \"south\"\n"),
    )
    .unwrap();
    assert_eq!(absent.num_rows(), 0);
    // A level that is not standardised has no standardised estimates.
    let strict = PARAMS.replace("min_level_exposed = 10", "min_level_exposed = 1000");
    let result = call("equity", &people(), &strict).unwrap();
    assert!(texts(&result, "status").iter().all(|s| s != "standardised"));
    assert!(
        floats(&result, "standardised_difference")
            .iter()
            .all(Option::is_none)
    );
}

#[test]
fn refusals_name_the_parameter() {
    let frame = people();
    let refused = |params: &str| {
        let error = call("equity", &frame, params).unwrap_err();
        assert_eq!(error.kind, Kind::Input);
        error.message
    };
    let message = refused(&PARAMS.replace("mix = \"condition\"", "mix = \"region\""));
    assert!(message.contains("also the axis"), "{message}");
    let message = refused(&PARAMS.replace("min_group_exposed = 3", "min_group_exposed = 0"));
    assert!(message.contains("min_group_exposed"), "{message}");
    let message = refused(&PARAMS.replace("cause = 1", "cause = 0"));
    assert!(message.contains("parameter cause"), "{message}");
    let message = refused(&PARAMS.replace("[5.0, 3.0]", "[5.0, 5.0]"));
    assert!(message.contains("named twice"), "{message}");
}
