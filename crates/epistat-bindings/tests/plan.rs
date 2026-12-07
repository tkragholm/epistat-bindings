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
    let main: Vec<_> = calls_of(&calls, "main_risk")
        .into_iter()
        .filter(|c| c.kind == "risk_difference")
        .collect();
    assert_eq!(main.len(), 2);
    let first = main[0];
    assert_eq!(first.outcome.as_deref(), Some("school_completion"));
    assert_eq!(first.reporting_age, None, "all cohorts");
    assert!(first.runs);
    let params = Params::from_toml(&first.params_toml().unwrap()).unwrap();
    // The reported ages and the curve grid, 16 to 26 in steps of 2.
    assert_eq!(params.ages, vec![16.0, 18.0, 20.0, 22.0, 24.0, 26.0]);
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
    // Two outcomes of main_risk, two axes, levels and interaction for each,
    // and one contrast of two levels.
    assert_eq!(by_group.len(), 10);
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
fn an_interaction_of_two_levels_is_a_heterogeneity_call_on_the_difference_scale() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let contrasts: Vec<_> = calls_of(&calls, "by_group")
        .into_iter()
        .filter(|c| c.kind == "heterogeneity")
        .collect();
    assert_eq!(contrasts.len(), 2, "one per outcome of main_risk");
    let first = contrasts[0];
    assert_eq!(first.outcome.as_deref(), Some("school_completion"));
    assert_eq!(first.axis.as_deref(), Some("region"));
    assert_eq!(text(first, "slice"), "interaction:school_completion:region");
    let params =
        epistat_bindings::heterogeneity::Params::from_toml(&first.params_toml().unwrap()).unwrap();
    assert_eq!(
        (params.low.as_str(), params.high.as_str()),
        ("north", "south")
    );
    assert_eq!(
        params.scales,
        [epistat_bindings::heterogeneity::Scale::Difference]
    );
    assert_eq!(params.replicates, 99, "the estimand's own replicates");
    assert_eq!(
        params.ages,
        [20.0, 24.0],
        "the reported ages, without the grid"
    );
}

#[test]
fn an_outcome_observed_in_full_is_one_call_per_reported_age() {
    let text = EXAMPLE.replace(
        "reporting_sets = \"all_cohorts\"",
        "reporting_sets = \"observed_in_full\"",
    );
    let calls = plan(&spec::read(&text).unwrap(), None).unwrap();
    let main: Vec<_> = calls_of(&calls, "main_risk")
        .into_iter()
        .filter(|c| c.kind == "risk_difference")
        .collect();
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
    assert_eq!(later.ages, vec![16.0, 18.0, 20.0, 22.0, 24.0, 26.0]);
    let subgroup = calls_of(&calls, "by_group")
        .into_iter()
        .find(|c| c.label.as_deref() == Some("school_completion_age_24_set"))
        .unwrap();
    let read = Params::from_toml(&subgroup.params_toml().unwrap()).unwrap();
    assert_eq!(
        read.ages,
        vec![24.0],
        "a refinement is read at its age only"
    );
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
fn a_markov_test_is_a_call_per_outcome_with_its_transitions() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let markov = calls_of(&calls, "markov");
    assert_eq!(markov.len(), 1);
    assert!(markov[0].runs);
    assert_eq!(text(markov[0], "slice"), "markov_test|activity");
    let params =
        epistat_bindings::markov_test::Params::from_toml(&markov[0].params_toml().unwrap())
            .unwrap();
    assert_eq!(params.states, ["studying", "working", "idle"]);
    assert_eq!(params.transitions[0], ["studying", "working"]);
    assert_eq!(params.landmarks, [18.0, 20.0]);
    assert_eq!((params.replicates, params.seed), (49, 99));
}

#[test]
fn a_kitagawa_is_a_call_per_value_split_over_the_mediator() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let split = calls_of(&calls, "decomposition");
    let labels: Vec<_> = split.iter().map(|c| c.label.as_deref().unwrap()).collect();
    assert_eq!(labels, ["on_benefit", "wage_income"]);
    assert_eq!(text(split[0], "slice"), "gap_decomposition|on_benefit");
    assert_eq!(split[1].columns[..2], ["wage_income", "activity"]);
    let params =
        epistat_bindings::kitagawa::Params::from_toml(&split[1].params_toml().unwrap()).unwrap();
    assert_eq!(
        (params.value.as_str(), params.by.as_str()),
        ("wage_income", "activity")
    );
    assert_eq!(params.replicates, 49);
    assert!(split[0].note.as_deref().unwrap().contains("at 18"));
}

#[test]
fn a_within_family_is_a_call_per_value_age_and_specification() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let fits = calls_of(&calls, "siblings");
    // Two ages, four values and three specifications, and a fourth
    // specification fitted to one value at one age.
    assert_eq!(fits.len(), 25);
    let last = fits[24];
    assert_eq!(
        text(last, "slice"),
        "sibling_lpm:adjusted_pooled:no_wage:22"
    );
    assert!(last.note.as_deref().unwrap().contains("at most 0"));
    let params =
        epistat_bindings::within_family::Params::from_toml(&last.params_toml().unwrap()).unwrap();
    assert_eq!(params.terms, ["exposed", "birth_year"]);
    assert!(params.pooled);
    let first = epistat_bindings::within_family::Params::from_toml(&fits[0].params_toml().unwrap())
        .unwrap();
    assert_eq!(first.terms, ["exposed"]);
    assert_eq!(first.value, "school_completion");
}

#[test]
fn a_specification_with_values_and_a_sample_is_fitted_where_it_says() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let kept: Vec<_> = calls_of(&calls, "siblings")
        .into_iter()
        .filter(|c| text(c, "slice").contains(":within_unrelated:"))
        .collect();
    assert_eq!(kept.len(), 1);
    assert_eq!(
        text(kept[0], "slice"),
        "sibling_lpm:within_unrelated:school_completion:22"
    );
    assert!(
        kept[0]
            .note
            .as_deref()
            .unwrap()
            .contains("keeps the rows where no_related_case is true")
    );
}

#[test]
fn a_negative_control_is_a_call_per_value_whose_shares_the_caller_adds() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let placebo = calls_of(&calls, "placebo");
    assert_eq!(placebo.len(), 2);
    assert_eq!(text(placebo[1], "slice"), "negative_control:missing_mark");
    let params =
        epistat_bindings::negative_control::Params::from_toml(&placebo[0].params_toml().unwrap())
            .unwrap();
    assert_eq!(params.stratum, ["entry_cohort", "sex", "region"]);
    let pools: Vec<_> = params.pools.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(pools, ["early", "late"]);
    assert_eq!(params.contrasts[0].first, "late");
    assert!(params.shares.is_empty());
    assert!(placebo[0].note.as_deref().unwrap().contains("`shares`"));
}

#[test]
fn a_sequence_typology_is_a_call_and_one_more_on_the_shorter_window() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let types = calls_of(&calls, "sequences");
    assert_eq!(types.len(), 2);
    assert!(types.iter().all(|call| call.runs));
    let params =
        epistat_bindings::sequence_typology::Params::from_toml(&types[0].params_toml().unwrap())
            .unwrap();
    assert_eq!((params.k, params.distance.as_str()), (4, "hamming"));
    assert_eq!(params.slice.as_deref(), Some("trajectory_types"));
    assert_eq!((params.replicates, params.stability_replicates), (199, 10));
    assert_eq!(params.null_replicates, 49);
    assert_eq!(params.null_slice, None);
    assert_eq!(params.sensitivity_distance.as_deref(), Some("om"));
    assert!(params.assignments);

    let window = types[1];
    assert_eq!(window.reads.as_deref(), Some("trajectory_types"));
    assert!(window.columns.iter().any(|c| c == "reference"));
    assert!(window.note.as_deref().unwrap().contains("from 16 to 21"));
    let params =
        epistat_bindings::sequence_typology::Params::from_toml(&window.params_toml().unwrap())
            .unwrap();
    assert_eq!(params.slice.as_deref(), Some("typology_window_comparison"));
    assert_eq!(
        (
            params.k,
            params.null_replicates,
            params.stability_replicates
        ),
        (4, 0, 0)
    );
    assert_eq!(params.sensitivity_distance, None);
    assert!(!params.assignments);
}

#[test]
fn an_equity_is_a_call_per_set_and_axis_and_per_status_age_and_axis() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let gradient = calls_of(&calls, "gradient");
    let slices: Vec<_> = gradient
        .iter()
        .map(|c| c.params.as_ref().unwrap()["slice"].as_str().unwrap())
        .collect();
    assert_eq!(
        slices,
        [
            "equity:school_completion:region",
            "equity:school_completion:income_band",
            "equity:first_idle_year:region",
            "equity:first_idle_year:income_band",
            "equity:idle_any:region",
            "equity:idle_any:income_band",
        ]
    );
    let first = gradient[0].params.as_ref().unwrap();
    assert_eq!(first["reference"].as_str(), Some("north"));
    assert!(
        gradient[1]
            .params
            .as_ref()
            .unwrap()
            .get("reference")
            .is_none()
    );
    assert!(gradient[0].columns.contains(&"condition_marker".to_owned()));
    let status = gradient[4].params.as_ref().unwrap();
    assert_eq!(status["ages"].as_array().unwrap().len(), 1);
    assert!(gradient[4].note.as_deref().unwrap().contains("idle"));
    for call in gradient {
        assert!(call.runs);
        epistat_bindings::equity::Params::from_toml(&call.params_toml().unwrap())
            .expect("the planned parameters are the call's");
    }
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
        if c.kind == "heterogeneity" {
            epistat_bindings::heterogeneity::Params::from_toml(&c.params_toml().unwrap()).unwrap();
        } else {
            Params::from_toml(&c.params_toml().unwrap()).unwrap();
        }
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
    // The event outcome, then two groups of the state outcome at two ages.
    assert_eq!(ranks.len(), 5);
    assert!(ranks.iter().all(|c| c.runs));
    let params = ranks[0].params.as_ref().unwrap();
    assert_eq!(
        params["slice"].as_str(),
        Some("rank_sets:school_completion:region")
    );
    assert_eq!(params["axis"].as_str(), Some("region"));
    assert!(!params.contains_key("stratum"), "a matched design");
    epistat_bindings::rank_sets::Params::from_toml(&ranks[0].params_toml().unwrap())
        .expect("the planned parameters are the call's");
    let states: Vec<_> = ranks[1..]
        .iter()
        .map(|c| (c.kind.as_str(), text(c, "slice"), c.label.clone().unwrap()))
        .collect();
    assert_eq!(states[0].0, "prevalence_rank_sets");
    assert_eq!(states[0].1, "rank_sets:active:region:20");
    assert_eq!(states[3].1, "rank_sets:idle_any:region:22");
    assert_eq!(states[3].2, "idle_any_at_22");
    assert_eq!(text(ranks[1], "value"), "active");
    assert_eq!(ranks[1].columns[0], "active");
    assert!(
        ranks[1]
            .note
            .as_deref()
            .unwrap()
            .contains("studying, working")
    );
    epistat_bindings::rank_sets::PrevalenceParams::from_toml(&ranks[1].params_toml().unwrap())
        .expect("the planned parameters are the call's");
}

#[test]
fn the_ratio_scale_is_a_risk_ratio_call_on_the_whole_frame() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let ratios: Vec<_> = calls_of(&calls, "main_risk")
        .into_iter()
        .filter(|c| c.kind == "risk_ratio")
        .collect();
    assert_eq!(ratios.len(), 2, "one per outcome");
    assert!(ratios.iter().all(|c| c.runs));
    let params = Params::from_toml(&ratios[0].params_toml().unwrap()).unwrap();
    assert_eq!(params.slice.as_deref(), Some("bands:school_completion"));
    assert!(params.overall && params.by.is_empty() && !params.draws);
    assert_eq!(params.ages, vec![16.0, 18.0, 20.0, 22.0, 24.0, 26.0]);
    assert_eq!(text(ratios[0], "draw"), "shared");
}

#[test]
fn the_concordance_is_one_call_whose_classifications_the_caller_adds() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let agreement = calls_of(&calls, "agreement");
    assert_eq!(agreement.len(), 2, "the masks and the definitions");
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
    assert_eq!(read.seed, 99);
    assert!(read.draws);
    assert_eq!(
        (read.min_sensitivity, read.min_kappa),
        (Some(0.9), Some(0.6))
    );
}

#[test]
fn the_definitions_are_a_second_concordance_under_their_own_root() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let second = calls_of(&calls, "agreement")[1];
    assert_eq!(second.label.as_deref(), Some("definition"));
    assert_eq!(
        second.columns,
        ["reference", "family", "condition_group", "narrow"]
    );
    assert!(
        second
            .note
            .as_deref()
            .unwrap()
            .contains("born_here is true")
    );
    let read =
        epistat_bindings::concordance::Params::from_toml(&second.params_toml().unwrap()).unwrap();
    assert_eq!(read.classifications, ["narrow"]);
    assert_eq!(
        read.seed,
        epistat_bindings::seed::slice_seed(99, "definition_comparison", 0)
    );
    assert_eq!(read.slice.as_deref(), Some("concordance"));
    assert!(!read.draws, "the definitions keep no draws unless asked");
    assert_eq!(read.min_kappa, Some(0.6));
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
    let read = |call: &Call| {
        epistat_bindings::mean_difference::Params::from_toml(&call.params_toml().unwrap()).unwrap()
    };
    // The profile's ages, the statistics asked for, and the sum.
    let profile = read(gap[0]);
    assert_eq!(profile.ages, [18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0]);
    assert_eq!(profile.quantiles, [0.5]);
    assert!(profile.cumulative);
    // The margins at the reported age.
    let margins = read(gap[1]);
    assert_eq!(margins.ages, [24.0]);
    assert!(!margins.cumulative);
    assert_eq!(
        margins.margins.as_deref(),
        Some("wage_income"),
        "the call splits it"
    );
}

#[test]
fn a_mean_difference_by_axes_has_its_margins_on_each_axis() {
    let source = EXAMPLE.replace(
        "margins = [\"any_wage\"]\n",
        "margins = [\"any_wage\"]\nby = [\"sex\", \"region\"]\n",
    );
    let calls = plan(&spec::read(&source).unwrap(), None).unwrap();
    let gap = calls_of(&calls, "earnings_gap");
    let by_axis: Vec<_> = gap.iter().filter(|c| c.axis.is_some()).collect();
    assert_eq!(by_axis.len(), 2, "one per axis, on the first measure");
    assert_eq!(by_axis[0].axis.as_deref(), Some("sex"));
    assert_eq!(by_axis[1].axis.as_deref(), Some("region"));
    assert_eq!(
        text(by_axis[0], "slice"),
        "subgroup:sex:wage_income:margins"
    );
    let read =
        epistat_bindings::mean_difference::Params::from_toml(&by_axis[0].params_toml().unwrap())
            .unwrap();
    assert_eq!(read.margins.as_deref(), Some("wage_income"));
    assert!(read.by.is_empty(), "the caller supplies a frame per level");
    assert_eq!(
        by_axis[0].label.as_deref(),
        Some("wage_income_margins"),
        "labelled as the margins of the whole frame are"
    );
    assert!(by_axis.iter().all(|c| c.runs));
    assert_eq!(
        gap.iter().filter(|c| c.axis.is_none()).count(),
        2,
        "the measure and the margins of the whole frame stay"
    );
}

#[test]
fn a_heterogeneity_is_a_call_per_set_of_its_outcomes() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let by_sex = calls_of(&calls, "by_sex");
    assert_eq!(by_sex.len(), 1, "the outcome it names");
    let call = by_sex[0];
    assert_eq!(call.kind, "heterogeneity");
    assert_eq!(call.axis.as_deref(), Some("sex"));
    assert_eq!(text(call, "slice"), "heterogeneity:school_completion:sex");
    let read =
        epistat_bindings::heterogeneity::Params::from_toml(&call.params_toml().unwrap()).unwrap();
    assert_eq!((read.low.as_str(), read.high.as_str()), ("girls", "boys"));
    assert_eq!(read.replicates, 99);
    assert_eq!(read.ages, [20.0, 24.0], "read at the reported ages");
    assert!(read.stratum.is_empty(), "a matched design");
}

#[test]
fn an_e_value_reads_the_ratio_call_of_each_set() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let robustness = calls_of(&calls, "robustness");
    assert_eq!(robustness.len(), 2);
    let call = robustness[0];
    assert_eq!(call.kind, "e_value");
    assert_eq!(call.reads.as_deref(), Some("bands:school_completion"));
    assert!(calls.iter().any(|c| c.kind == "risk_ratio"
        && c.params.as_ref().unwrap()["slice"].as_str() == call.reads.as_deref()));
    let read = epistat_bindings::e_value::Params::from_toml(&call.params_toml().unwrap()).unwrap();
    assert_eq!(read.ages, [20.0, 24.0]);
}

#[test]
fn the_school_absence_contrasts_are_mean_differences_by_cell() {
    let calls = plan(&spec::read(EXAMPLE).unwrap(), None).unwrap();
    let attendance = calls_of(&calls, "attendance");
    let slices: Vec<_> = attendance
        .iter()
        .filter(|c| c.runs)
        .map(|c| text(c, "slice"))
        .collect();
    assert_eq!(
        slices,
        [
            "absence:grades_6_7:overall",
            "absence:grades_6_7:condition_marker",
            "absence:eligible_cohorts:19:overall",
            "absence:with_grade_7_absence:19:overall",
            "absence:with_grade_7_absence:19:absence_band_7",
            "absence:with_grade_7_absence:19:mark_band_7",
        ]
    );
    let read = |call: &Call| {
        epistat_bindings::mean_difference::Params::from_toml(&call.params_toml().unwrap()).unwrap()
    };
    let overall = read(attendance[0]);
    assert_eq!(
        overall.values,
        [
            "absent_share",
            "sick_share",
            "illegal_share",
            "absent_ge_15",
            "sick_ge_15"
        ]
    );
    assert!(overall.ages.is_empty() && overall.by.is_empty());
    assert_eq!(overall.replicates, 77);
    let by_marker = read(attendance[1]);
    assert_eq!(by_marker.by, ["condition_marker"]);
    assert!(
        !by_marker.overall && by_marker.stratum.is_empty(),
        "a matched design"
    );
    let decomposition = attendance.last().unwrap();
    assert!(!decomposition.runs);
}

#[test]
fn a_kitagawa_splits_over_each_column_at_each_age() {
    let calls = planned(
        "split",
        "[estimands.split]\nkind = \"kitagawa\"\noutcomes = [\"school_completion\"]\n\
         mediator_columns = [\"absence\", \"marks\"]\nages = [20, 24]\nreplicates = 0\n",
    );
    let slices: Vec<String> = calls.iter().map(|c| text(c, "slice")).collect();
    assert_eq!(
        slices,
        [
            "gap_decomposition|school_completion|absence|20",
            "gap_decomposition|school_completion|marks|20",
            "gap_decomposition|school_completion|absence|24",
            "gap_decomposition|school_completion|marks|24",
        ]
    );
    assert_eq!(calls[1].axis.as_deref(), Some("marks"));
    assert_eq!(calls[2].reporting_age, Some(24.0));
    assert_eq!(calls[1].columns[..2], ["school_completion", "marks"]);
    assert_eq!(text(&calls[1], "by"), "marks");
}

#[test]
fn a_state_occupation_takes_ages_and_slices_of_its_own() {
    let calls = planned(
        "finer",
        "[estimands.finer]\nkind = \"state_occupation\"\noutcomes = [\"activity\"]\n\
         also = [\"time_in_state\"]\nages = [20]\nslice = \"finer:{outcome}\"\n\
         time_in_state_slice = \"years:{outcome}\"\n",
    );
    assert_eq!(calls.len(), 1);
    let params =
        epistat_bindings::state_occupation::Params::from_toml(&calls[0].params_toml().unwrap())
            .unwrap();
    assert_eq!(params.ages, [20.0]);
    assert_eq!(params.slice.as_deref(), Some("finer:activity"));
    assert_eq!(
        params.time_in_state_slice.as_deref(),
        Some("years:activity")
    );
}

/// The calls of estimand `name` in the example as version 0.8, with reporting
/// sets and `section` added.
fn planned(name: &str, section: &str) -> Vec<Call> {
    let text = EXAMPLE
        .replacen("version = \"0.5\"", "version = \"0.8\"", 1)
        .replacen("\"all_cohorts\"", "\"observed_in_full\"", 1);
    let spec = spec::read(&format!("{text}\n{section}")).unwrap();
    plan(&spec, None)
        .unwrap()
        .into_iter()
        .filter(|c| c.estimand == name)
        .collect()
}

#[test]
fn samples_are_the_levels_of_one_call_per_reporting_set() {
    let calls = planned(
        "checks",
        "[estimands.checks]\nkind = \"risk_difference\"\noutcomes = [\"school_completion\"]\n\
         samples = [\"resident\", \"complete\"]\nages = [20, 24]\nslice = \"check:{outcome}:{label}\"\n",
    );
    let slices: Vec<String> = calls.iter().map(|c| text(c, "slice")).collect();
    assert_eq!(
        slices,
        [
            "check:school_completion:school_completion",
            "check:school_completion:school_completion_age_24_set"
        ]
    );
    for (call, age) in calls.iter().zip([20.0, 24.0]) {
        assert_eq!(call.reporting_age, Some(age));
        assert_eq!(call.axis, None);
        assert_eq!(call.columns.last().map(String::as_str), Some("sample"));
        let params = Params::from_toml(&call.params_toml().unwrap()).unwrap();
        assert_eq!(params.ages, [20.0, 24.0]);
        assert_eq!(params.by, ["sample"]);
        assert!(!params.overall && params.stratum.is_empty());
        assert_eq!(text(call, "draw"), "per_cell");
        assert!(call.note.as_ref().unwrap().contains("resident, complete"));
    }
}

#[test]
fn ages_and_a_slice_replace_those_of_a_refining_risk_difference() {
    let calls = planned(
        "levels",
        "[estimands.levels]\nkind = \"risk_difference\"\nof = \"main_risk\"\nby = [\"sex\"]\n\
         interactions = [{ by = \"sex\", low = \"a\", high = \"b\" }]\nages = [20, 24]\n\
         slice = \"check:{axis}:{label}\"\n",
    );
    let levels = calls.iter().find(|c| c.kind == "risk_difference").unwrap();
    assert_eq!(text(levels, "slice"), "check:sex:school_completion");
    let ages = |call: &Call| call.params.as_ref().unwrap()["ages"].to_string();
    assert_eq!(ages(levels), "[20.0, 24.0]");
    // The interaction keeps its own slice and the set's own age.
    let interaction = calls.iter().find(|c| c.kind == "heterogeneity").unwrap();
    assert_eq!(
        text(interaction, "slice"),
        "interaction:school_completion:sex"
    );
    assert_eq!(ages(interaction), "[20.0]");
}

#[test]
fn ages_and_a_slice_replace_those_of_a_mean_difference() {
    let calls = planned(
        "fixed",
        "[estimands.fixed]\nkind = \"mean_difference\"\noutcomes = [\"earnings\"]\n\
         statistics = [\"mean\"]\nages = [20, 24]\nslice = \"fixed:{outcome}:{label}\"\n",
    );
    let [call] = calls.as_slice() else {
        panic!("one call for the one measure");
    };
    let label = call.label.as_ref().unwrap();
    assert_eq!(text(call, "slice"), format!("fixed:earnings:{label}"));
    assert_eq!(
        call.params.as_ref().unwrap()["ages"].to_string(),
        "[20.0, 24.0]"
    );
}

#[test]
fn a_generic_slice_names_the_outcome_and_age_of_each_call() {
    let section = "[estimands.kin]\nkind = \"resampled_mean_difference\"\n\
                   outcomes = [\"school_completion\"]\nages = [20, 24]\nvalue = \"done\"\n\
                   slice = \"kin:{outcome}:{age}\"\n";
    let calls = planned("kin", section);
    let slices: Vec<String> = calls.iter().map(|c| text(c, "slice")).collect();
    assert_eq!(
        slices,
        ["kin:school_completion:20", "kin:school_completion:24"]
    );
    // The value column is the one the parameter names.
    assert_eq!(calls[0].columns, ["done", "exposed", "family"]);
}

#[test]
fn an_equity_without_states_keeps_the_outcomes_it_names_at_its_ages() {
    let calls = planned(
        "mix",
        "[estimands.mix]\nkind = \"equity\"\nof = \"main_risk\"\nby = [\"region\"]\nmix = \"cause\"\n\
         min_level_exposed = 5\nmin_group_exposed = 2\noutcomes = [\"school_completion\"]\nages = [20, 24]\n",
    );
    let slices: Vec<String> = calls.iter().map(|c| text(c, "slice")).collect();
    assert_eq!(
        slices,
        [
            "equity:school_completion:region",
            "equity:school_completion_age_24_set:region"
        ]
    );
    for call in &calls {
        assert_eq!(
            call.params.as_ref().unwrap()["ages"].to_string(),
            "[20.0, 24.0]"
        );
    }
}

#[test]
fn levels_with_their_own_weights_are_not_standardised() {
    let text = EXAMPLE
        .replacen("version = \"0.5\"", "version = \"0.7\"", 1)
        .replacen("\"all_cohorts\"", "\"observed_in_full\"", 1)
        .replace("design = \"exact_matched\"", "design = \"standardised\"");
    let runs = |more: &str| -> Vec<Call> {
        let section = format!(
            "[estimands.runs]\nkind = \"heterogeneity\"\nof = \"main_risk\"\n\
             outcomes = [\"school_completion\"]\nby = \"run\"\nlow = \"other\"\nhigh = \"main\"\n\
             scales = [\"difference\"]\nslice = \"runs:{{axis}}:{{label}}\"\n{more}"
        );
        let calls = plan(&spec::read(&format!("{text}\n{section}")).unwrap(), None).unwrap();
        calls.into_iter().filter(|c| c.estimand == "runs").collect()
    };
    let own = runs("own_weights = true\n");
    let slices: Vec<String> = own.iter().map(|c| self::text(c, "slice")).collect();
    assert_eq!(
        slices,
        [
            "runs:run:school_completion",
            "runs:run:school_completion_age_24_set"
        ]
    );
    for call in &own {
        assert_eq!(
            call.columns,
            ["time", "event", "weight", "exposed", "family", "run"]
        );
        assert!(!call.params.as_ref().unwrap().contains_key("stratum"));
    }
    assert!(
        runs("")
            .iter()
            .all(|c| c.params.as_ref().unwrap().contains_key("stratum"))
    );
}
