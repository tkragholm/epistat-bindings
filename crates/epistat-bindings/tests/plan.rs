//! The calls a specification implies, on the invented example study.

use epistat_bindings::plan::{Call, plan};
use epistat_bindings::risk_difference::Params;
use epistat_bindings::spec;

const EXAMPLE: &str = include_str!("data/example.toml");

fn calls_of<'a>(calls: &'a [Call], estimand: &str) -> Vec<&'a Call> {
    calls.iter().filter(|c| c.estimand == estimand).collect()
}

fn text(call: &Call, key: &str) -> String {
    call.params.as_ref().unwrap()[key]
        .as_str()
        .unwrap()
        .to_owned()
}

#[test]
fn a_risk_difference_over_outcomes_is_one_call_per_outcome() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let main: Vec<_> = calls_of(&calls, "main_risk");
    assert_eq!(main.len(), 2);
    let first = main[0];
    assert_eq!(first.outcome.as_deref(), Some("school_completion"));
    assert_eq!(first.reporting_age, None, "all cohorts");
    assert!(first.runs);
    let params = Params::from_toml(&first.params_toml().unwrap()).unwrap();
    assert_eq!(params.ages, vec![20.0, 24.0]);
    assert_eq!(
        (params.replicates, params.seed, params.level),
        (199, 99, 0.9)
    );
    assert_eq!(params.slice.as_deref(), Some("primary:school_completion"));
    assert!(params.overall && params.by.is_empty());
    assert_eq!(
        first.columns,
        ["time", "event", "weight", "exposed", "family"]
    );
}

#[test]
fn a_refining_risk_difference_is_one_call_per_axis_and_its_interaction() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let by_group = calls_of(&calls, "by_group");
    // Two outcomes of main_risk, two axes, levels and interaction for each.
    assert_eq!(by_group.len(), 8);
    let levels = by_group[0];
    assert_eq!(levels.axis.as_deref(), Some("sex"));
    let params = Params::from_toml(&levels.params_toml().unwrap()).unwrap();
    assert_eq!(params.replicates, 99, "the estimand's own replicates");
    assert_eq!(params.by, ["sex"]);
    assert!(!params.overall);
    assert_eq!(text(levels, "slice"), "subgroup:sex:school_completion");
    assert_eq!(text(levels, "draw"), "per_cell");
    let interaction = by_group[1];
    assert_eq!(
        text(interaction, "slice"),
        "interaction:school_completion:sex"
    );
    assert_eq!(text(interaction, "draw"), "shared");
    assert!(
        Params::from_toml(&interaction.params_toml().unwrap())
            .unwrap()
            .draws
    );
}

#[test]
fn an_outcome_observed_in_full_is_one_call_per_reported_age() {
    let text = EXAMPLE.replace(
        "reporting_sets = \"all_cohorts\"",
        "reporting_sets = \"observed_in_full\"",
    );
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let main: Vec<_> = calls_of(&calls, "main_risk");
    let labels: Vec<_> = main
        .iter()
        .map(|c| (c.label.clone().unwrap(), c.reporting_age))
        .collect();
    assert_eq!(
        labels,
        [
            ("school_completion".to_owned(), Some(20.0)),
            ("school_completion_age_24_set".to_owned(), Some(24.0)),
            ("first_idle_year".to_owned(), Some(22.0)),
        ]
    );
    let later = Params::from_toml(&main[1].params_toml().unwrap()).unwrap();
    assert_eq!(later.ages, vec![24.0]);
    assert_eq!(
        later.slice.as_deref(),
        Some("primary:school_completion_age_24_set")
    );
}

#[test]
fn an_arm_plans_the_estimands_it_runs() {
    let read = spec::read(EXAMPLE).unwrap();
    let calls = plan(&read, Some("inpatient_only")).unwrap();
    let mut estimands: Vec<_> = calls.iter().map(|c| c.estimand.as_str()).collect();
    estimands.dedup();
    assert_eq!(estimands, ["main_risk", "occupancy"]);
    // An arm draws the same seeds as the study.
    let study = plan(&read, None).unwrap();
    assert_eq!(calls[0].params, calls_of(&study, "main_risk")[0].params);
    assert!(plan(&read, Some("nonesuch")).is_err());
}

#[test]
fn a_kind_without_a_call_is_listed_with_a_note() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let markov = calls_of(&calls, "markov");
    assert_eq!(markov.len(), 1);
    assert!(!markov[0].runs && markov[0].params.is_none());
    assert!(markov[0].note.as_deref().unwrap().contains("markov_test"));
    let ratio = calls
        .iter()
        .filter(|c| c.estimand == "main_risk" && !c.runs)
        .count();
    assert_eq!(ratio, 0, "the example asks for the difference scale only");
}

#[test]
fn the_state_occupation_reads_the_states_and_the_absorbing_state() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let occupancy = calls_of(&calls, "occupancy");
    assert_eq!(occupancy.len(), 2);
    let params = occupancy[0].params.as_ref().unwrap();
    let states: Vec<_> = params["states"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap())
        .collect();
    assert_eq!(states, ["studying", "working", "idle", "death"]);
    assert_eq!(params["slice"].as_str(), Some("activity"));
    assert_eq!(params["origin"].as_float(), Some(16.0));
    assert!(occupancy[0].runs);
    epistat_bindings::state_occupation::Params::from_toml(&occupancy[0].params_toml().unwrap())
        .expect("the planned parameters are the call's");
}

#[test]
fn the_weights_are_recomputed_only_under_standardisation() {
    let matched = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let reweighted = calls_of(&matched, "reweighted");
    assert!(reweighted.iter().all(|c| !c.runs && c.note.is_some()));
    let text = EXAMPLE.replace("design = \"exact_matched\"", "design = \"standardised\"");
    let standardised = plan(&spec::read(&text).unwrap(), None).unwrap();
    let reweighted = calls_of(&standardised, "reweighted");
    assert_eq!(reweighted.len(), 1, "one reporting set under all_cohorts");
    assert!(reweighted.iter().all(|c| c.runs));
    let params = reweighted[0].params.as_ref().unwrap();
    assert_eq!(
        params["slice"].as_str(),
        Some("weights_recomputed:school_completion")
    );
    assert_eq!(params["replicates"].as_integer(), Some(49));
    let keys: Vec<_> = params["stratum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|k| k.as_str().unwrap())
        .collect();
    assert_eq!(keys, ["entry_cohort", "sex", "region"]);
    assert!(reweighted[0].columns.iter().any(|c| c == "region"));
    epistat_bindings::weights_recomputed::Params::from_toml(&reweighted[0].params_toml().unwrap())
        .expect("the planned parameters are the call's");
}

#[test]
fn a_standardised_subgroup_takes_the_comparisons_strata() {
    let matched = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    assert!(
        calls_of(&matched, "by_group").iter().all(|c| !c
            .params
            .as_ref()
            .unwrap()
            .contains_key("stratum"))
    );
    let text = EXAMPLE.replace("design = \"exact_matched\"", "design = \"standardised\"");
    let standardised = plan(&spec::read(&text).unwrap(), None).unwrap();
    for c in calls_of(&standardised, "by_group") {
        let params = c.params.as_ref().unwrap();
        assert_eq!(params["stratum"].as_array().unwrap().len(), 3);
        assert!(c.columns.iter().any(|column| column == "region"));
        Params::from_toml(&c.params_toml().unwrap()).unwrap();
    }
    assert!(
        calls_of(&standardised, "main_risk")
            .iter()
            .filter(|c| c.runs)
            .all(|c| !c.params.as_ref().unwrap().contains_key("stratum"))
    );
}

#[test]
fn the_rank_sets_rank_the_levels_of_their_column() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let ranks = calls_of(&calls, "ranks");
    assert_eq!(ranks.len(), 1);
    assert!(ranks[0].runs);
    let params = ranks[0].params.as_ref().unwrap();
    assert_eq!(
        params["slice"].as_str(),
        Some("rank_sets:school_completion:region")
    );
    assert_eq!(params["axis"].as_str(), Some("region"));
    assert!(!params.contains_key("stratum"), "a matched design");
    epistat_bindings::rank_sets::Params::from_toml(&ranks[0].params_toml().unwrap())
        .expect("the planned parameters are the call's");
    let unnamed = EXAMPLE.replace("by = \"region\"\n", "");
    let calls = plan(&spec::read(&unnamed).unwrap(), None).unwrap();
    assert!(calls_of(&calls, "ranks").iter().all(|c| !c.runs));
}

#[test]
fn the_ratio_scale_is_a_risk_ratio_call_on_the_whole_frame() {
    let both = EXAMPLE.replace(
        "scales = [\"difference\"]",
        "scales = [\"difference\", \"ratio\"]",
    );
    let calls = plan(&spec::read(&both).unwrap(), None).unwrap();
    let ratios: Vec<_> = calls_of(&calls, "main_risk")
        .into_iter()
        .filter(|c| c.kind == "risk_ratio")
        .collect();
    assert_eq!(ratios.len(), 2, "one per outcome");
    assert!(ratios.iter().all(|c| c.runs));
    let params = Params::from_toml(&ratios[0].params_toml().unwrap()).unwrap();
    assert_eq!(params.slice.as_deref(), Some("bands:school_completion"));
    assert!(params.overall && params.by.is_empty() && !params.draws);
    assert_eq!(text(ratios[0], "draw"), "shared");
}

#[test]
fn the_concordance_is_one_call_whose_classifications_the_caller_adds() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let agreement = calls_of(&calls, "agreement");
    assert_eq!(agreement.len(), 1);
    let call = agreement[0];
    assert!(call.runs && call.note.is_some());
    assert_eq!(call.columns, ["reference", "family", "condition_group"]);
    assert_eq!(text(call, "slice"), "concordance");
    let params = format!(
        "{}classifications = [\"short\"]\n",
        call.params_toml().unwrap()
    );
    let read = epistat_bindings::concordance::Params::from_toml(&params).unwrap();
    assert_eq!(
        (read.replicates, read.by.as_deref()),
        (99, Some("condition_group"))
    );
}

#[test]
fn a_mean_difference_is_a_call_per_measure_and_one_for_the_margins() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let gap = calls_of(&calls, "earnings_gap");
    let labels: Vec<&str> = gap.iter().filter_map(|c| c.label.as_deref()).collect();
    assert_eq!(labels, ["wage_income", "wage_income_margins"]);
    assert_eq!(text(gap[0], "slice"), "primary:wage_income:all");
    assert_eq!(
        gap[1].columns[..3],
        ["wage_income_zero", "wage_income", "wage_income_positive"]
    );
    for call in gap {
        let read =
            epistat_bindings::mean_difference::Params::from_toml(&call.params_toml().unwrap())
                .unwrap();
        assert_eq!(read.ages, [24.0]);
    }
}
