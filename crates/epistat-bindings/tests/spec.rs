//! The specification reader on an invented example that uses every part of
//! the schema, and on copies of it with one fault each.

use epistat_bindings::Kind;
use epistat_bindings::spec::{
    self, AgeRule, Allocation, ArmEstimands, Builder, BuilderOptions, Design, EnrolmentReference,
    Estimand, Index, LastYear, Lookback, Residual, Socio13Options, StartAge, StudentCode,
};

const EXAMPLE: &str = include_str!("data/example.toml");

/// The example with `from` replaced by `to`, once.
fn with(from: &str, to: &str) -> String {
    assert_eq!(
        EXAMPLE.matches(from).count(),
        1,
        "{from:?} is not unique in the example"
    );
    EXAMPLE.replacen(from, to, 1)
}

/// The message of the error `text` gives, checked to be of `kind`.
fn refused(text: &str, kind: Kind) -> String {
    let error = spec::read(text).expect_err("the reader refuses this specification");
    assert_eq!(error.kind, kind, "{}", error.message);
    error.message
}

fn starts(message: &str, path: &str) {
    assert!(message.starts_with(&format!("{path}: ")), "{message}");
}

fn socio13(options: &BuilderOptions) -> &Socio13Options {
    let BuilderOptions::Socio13(options) = options else {
        panic!("SOCIO13 options expected");
    };
    options
}

#[test]
fn the_example_reads_with_its_values() {
    let s = spec::read(EXAMPLE).unwrap();
    assert_eq!(s.version.to_string(), "0.1");
    assert_eq!(s.study.name, "example_study");
    assert_eq!(s.units.age_rule, AgeRule::Days365_25);
    assert_eq!(s.population.index, Index::Age { age: 16.0 });
    assert_eq!(s.population.entry_years.last, LastYear::Year(2010));
    assert_eq!(
        s.exposure.window.as_ref().unwrap().start_age,
        StartAge::Age(6.0)
    );
    assert_eq!(
        s.markers["inhaler_wide"].extends.as_deref(),
        Some("inhaler")
    );
    assert_eq!(s.comparison.design, Design::ExactMatched);
    assert_eq!(s.comparison.fallbacks, Some(vec![4, 2]));
    assert_eq!(s.outcomes.len(), 6);
    assert_eq!(s.estimands.len(), 14);
    assert_eq!(s.arms.len(), 5);
    assert_eq!(s.inference.level, 0.9);
    assert!(!s.outcomes["care_costs"].enabled);
    let Estimand::RiskDifference(by_group) = &s.estimands["by_group"] else {
        panic!("by_group is a risk difference");
    };
    assert_eq!(by_group.of.as_deref(), Some("main_risk"));
    assert!(by_group.interaction);
}

#[test]
fn every_builder_and_estimand_kind_is_used() {
    let s = spec::read(EXAMPLE).unwrap();
    let json: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
    let mut kinds: Vec<&str> = json["estimands"]
        .as_object()
        .unwrap()
        .values()
        .map(|e| e["kind"].as_str().unwrap())
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(kinds.len(), 13, "{kinds:?}");
    let mut builders: Vec<Builder> = s.outcomes.values().map(|o| o.builder).collect();
    builders.sort_unstable();
    builders.dedup();
    assert_eq!(builders.len(), 5);
}

#[test]
fn study_level_builder_options_reach_every_outcome_and_yield_to_its_own() {
    let s = spec::read(EXAMPLE).unwrap();
    let activity = socio13(&s.outcomes["activity"].options);
    assert_eq!(activity.residual, Residual::PositiveCodes);
    assert_eq!(activity.student_code, StudentCode::InactiveOther);
    assert_eq!(activity.enrolment_reference, EnrolmentReference::AnyOverlap);
    let idle = socio13(&s.outcomes["first_idle_year"].options);
    assert_eq!(idle.residual, Residual::PositiveCodes);
    assert_eq!(
        idle.enrolment_reference,
        EnrolmentReference::Day { month: 8, day: 15 }
    );
    let BuilderOptions::Income(earnings) = &s.outcomes["earnings"].options else {
        panic!("earnings has income options");
    };
    assert_eq!(earnings.allocation, Allocation::DominantYear);
    assert!(!earnings.full_years_only);
    assert_eq!(
        socio13(&s.builders["labour_status.socio13"]).residual,
        Residual::PositiveCodes
    );
}

#[test]
fn every_arm_resolves_to_its_changed_keys() {
    let s = spec::read(EXAMPLE).unwrap();
    for name in s.arms.keys() {
        let arm = s.arm(name).unwrap_or_else(|e| panic!("arm {name}: {e}"));
        assert_eq!(arm.arm.as_deref(), Some(name.as_str()));
        assert!(arm.arms.is_empty());
    }
    let any_age = s.arm("any_age").unwrap();
    assert_eq!(any_age.exposure.window.unwrap().start_age, StartAge::Any);
    assert_eq!(
        any_age.population.restrict.as_deref(),
        Some("born_in_country")
    );
    assert_eq!(any_age.exposure.lookback, Lookback::AsObserved);
    // A study-level option changed by an arm reaches every outcome of the builder.
    let negative = s.arm("negative_residual").unwrap();
    for outcome in ["activity", "first_idle_year"] {
        assert_eq!(
            socio13(&negative.outcomes[outcome].options).residual,
            Residual::Negative
        );
    }
    let weighted = s.arm("weighted_earnings").unwrap();
    let BuilderOptions::Income(income) = &weighted.outcomes["earnings"].options else {
        panic!("earnings has income options");
    };
    assert_eq!(income.allocation, Allocation::Weighted);
    // Everything an arm does not change stays as it was.
    let standardised = s.arm("standardised").unwrap();
    assert_eq!(standardised.comparison.design, Design::Standardised);
    assert_eq!(standardised.outcomes, s.outcomes);
    assert!(
        s.arm("no_such_arm")
            .unwrap_err()
            .message
            .contains("there is no arm")
    );
}

#[test]
fn the_headline_estimands_are_declared() {
    let s = spec::read(EXAMPLE).unwrap();
    assert_eq!(s.headline, ["main_risk", "occupancy"]);
    assert_eq!(
        s.arms["inpatient_only"].estimands,
        Some(ArmEstimands::Headline)
    );
    assert_eq!(
        s.arm_estimands("inpatient_only").unwrap(),
        ["main_risk", "occupancy"]
    );
    assert_eq!(
        s.arm_estimands("standardised").unwrap(),
        ["main_risk", "earnings_gap"]
    );
    assert_eq!(s.arm_estimands("any_age").unwrap().len(), 14);
    let none = with(
        "scales = [\"difference\"]\nheadline = true",
        "scales = [\"difference\"]",
    )
    .replace(
        "also = [\"time_in_state\"]\nheadline = true",
        "also = [\"time_in_state\"]",
    );
    starts(&refused(&none, Kind::Spec), "arms.inpatient_only.estimands");
}

/// The example as version 0.0: without the keys version 0.1 added.
fn version_0_0() -> String {
    let start = EXAMPLE.find("# Options for every outcome").unwrap();
    let end = EXAMPLE.find("[outcomes.school_completion]").unwrap();
    let mut text = format!("{}{}", &EXAMPLE[..start], &EXAMPLE[end..]);
    for (from, to) in [
        ("version = \"0.1\"", "version = \"0\""),
        ("headline = true\n", ""),
        (
            "\"builders.labour_status.socio13.residual\" = \"negative\"",
            "\"outcomes.activity.residual\" = \"negative\"",
        ),
    ] {
        text = text.replace(from, to);
    }
    text
}

#[test]
fn version_0_0_reads_without_the_keys_of_0_1() {
    let s = spec::read(&version_0_0()).unwrap();
    assert_eq!(s.version.to_string(), "0");
    assert!(s.headline.is_empty() && s.builders.is_empty());
    let m = s.arm_estimands("inpatient_only").unwrap_err().message;
    assert!(m.contains("does not declare its headline estimands"), "{m}");
    let with_builders = version_0_0().replace(
        "[outcomes.school_completion]",
        "[builders.income.ind]\nallocation = \"weighted\"\n\n[outcomes.school_completion]",
    );
    starts(&refused(&with_builders, Kind::Spec), "builders");
    let with_headline = version_0_0().replace(
        "scales = [\"difference\"]",
        "scales = [\"difference\"]\nheadline = true",
    );
    starts(
        &refused(&with_headline, Kind::Spec),
        "estimands.main_risk.headline",
    );
}

#[test]
fn the_json_form_carries_the_values() {
    let s = spec::read(EXAMPLE).unwrap();
    let json: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
    assert_eq!(json["version"], "0.1");
    assert_eq!(json["population"]["entry_years"]["last"], 2010);
    assert_eq!(json["exposure"]["window"]["start_age"], 6.0);
    assert_eq!(json["estimands"]["main_risk"]["kind"], "risk_difference");
    assert_eq!(
        json["headline"],
        serde_json::json!(["main_risk", "occupancy"])
    );
    assert_eq!(
        json["builders"]["income.ind"]["allocation"],
        "dominant_year"
    );
    assert_eq!(
        json["outcomes"]["first_idle_year"]["options"]["enrolment_reference"],
        "08-15"
    );
    assert_eq!(json["arms"]["inpatient_only"]["estimands"], "headline");
    assert_eq!(
        json["arms"]["any_age"]["set"]["exposure.window.start_age"],
        "any"
    );
}

#[test]
fn the_version_is_checked_first() {
    let m = refused(&with("version = \"0.1\"", "version = \"1\""), Kind::Spec);
    starts(&m, "spec.version");
    assert!(
        m.contains("reads major version 0 up to minor version 1"),
        "{m}"
    );
    starts(
        &refused(&with("version = \"0.1\"", "version = \"0.2\""), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("version = \"0.1\"", "version = \"zero\""), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("version = \"0.1\"", "version = 0"), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("[spec]\nversion = \"0.1\"\n", ""), Kind::Spec),
        "spec.version",
    );
}

#[test]
fn toml_that_does_not_parse_is_refused_with_its_line() {
    let m = refused(&with("currency = \"DKK\"", "currency = DKK"), Kind::Spec);
    assert!(m.starts_with("not valid TOML"), "{m}");
    assert!(m.contains("line"), "{m}");
}

#[test]
fn an_unknown_key_is_refused_by_its_path() {
    let m = refused(
        &with("group = \"window\"", "group = \"window\"\nwidth = 3"),
        Kind::Spec,
    );
    starts(&m, "exposure.window.width");
    assert!(m.contains("unknown field"), "{m}");
    starts(
        &refused(&with("[units]", "[units]\nfx = 1"), Kind::Spec),
        "units.fx",
    );
    starts(
        &refused(
            &with("[disclosure]", "[disclose]\nx = 1\n[disclosure]"),
            Kind::Spec,
        ),
        "disclose",
    );
}

#[test]
fn a_value_outside_its_vocabulary_is_refused_by_its_path() {
    let m = refused(
        &with("start_age = 6", "start_age = \"anytime\""),
        Kind::Spec,
    );
    starts(&m, "exposure.window.start_age");
    assert!(m.contains("an age or \"any\""), "{m}");
    let m = refused(
        &with("age_rule = \"days_365_25\"", "age_rule = \"civil\""),
        Kind::Spec,
    );
    starts(&m, "units.age_rule");
    assert!(m.contains("civil_date") && m.contains("days_365_25"), "{m}");
    starts(
        &refused(&with("last = 2010", "last = 2010.5"), Kind::Spec),
        "population.entry_years.last",
    );
    starts(
        &refused(
            &with(
                "diagnosis_positions = [\"action\"]",
                "diagnosis_positions = [\"action\", \"tertiary\"]",
            ),
            Kind::Spec,
        ),
        "exposure.diagnosis_positions[1]",
    );
}

#[test]
fn builder_options_are_the_builders_own() {
    let m = refused(
        &with(
            "enrolment_reference = \"08-15\"",
            "enrolment_reference = \"08-15\"\nallocation = \"weighted\"",
        ),
        Kind::Spec,
    );
    starts(&m, "outcomes.first_idle_year.allocation");
    assert!(m.contains("labour_status.socio13"), "{m}");
    let m = refused(
        &with(
            "event = \"completed_school\"",
            "event = \"completed_school\"\nresidual = \"negative\"",
        ),
        Kind::Spec,
    );
    starts(&m, "outcomes.school_completion.residual");
    assert!(m.contains("takes no options"), "{m}");
    starts(
        &refused(
            &with(
                "enrolment_reference = \"08-15\"",
                "enrolment_reference = \"02-29\"",
            ),
            Kind::Spec,
        ),
        "outcomes.first_idle_year.enrolment_reference",
    );
    let m = refused(
        &with(
            "kind = \"state\"\nbuilder = \"labour_status.dream\"",
            "kind = \"amount\"\nbuilder = \"labour_status.dream\"",
        ),
        Kind::Spec,
    );
    starts(&m, "outcomes.weekly_activity.kind");
    assert!(m.contains("does not return amount outcomes"), "{m}");
}

#[test]
fn study_level_builder_options_are_checked_where_they_are_written() {
    let m = refused(
        &with(
            "student_code = \"inactive_other\"",
            "student_code = \"inactive_other\"\nallocation = \"weighted\"",
        ),
        Kind::Spec,
    );
    starts(&m, "builders.labour_status.socio13.allocation");
    let m = refused(
        &with("[builders.income.ind]", "[builders.income.tax]"),
        Kind::Spec,
    );
    starts(&m, "builders.income.tax");
    assert!(m.contains("there is no builder \"income.tax\""), "{m}");
    let m = refused(
        &with(
            "[builders.income.ind]",
            "[builders.education.kotre_uddf]\nx = 1\n\n[builders.income.ind]",
        ),
        Kind::Spec,
    );
    starts(&m, "builders.education.kotre_uddf.x");
}

#[test]
fn outcomes_are_checked_against_the_time_axis() {
    starts(
        &refused(
            &with("reported_at = [20, 24]", "reported_at = [20, 27]"),
            Kind::Spec,
        ),
        "outcomes.school_completion.reported_at[1]",
    );
    starts(
        &refused(&with("primary_at = 24", "primary_at = 22"), Kind::Spec),
        "outcomes.school_completion.primary_at",
    );
    starts(
        &refused(&with("event = \"idle\"\n", ""), Kind::Spec),
        "outcomes.first_idle_year.event",
    );
}

#[test]
fn references_between_tables_are_checked() {
    let m = refused(
        &with(
            "outcomes = [\"school_completion\"]\nreplicates = 50",
            "outcomes = [\"completion\"]\nreplicates = 50",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.ranks.outcomes[0]");
    assert!(m.contains("no outcome \"completion\""), "{m}");
    let m = refused(
        &with("outcomes = [\"earnings\"]", "outcomes = [\"activity\"]"),
        Kind::Spec,
    );
    starts(&m, "estimands.earnings_gap.outcomes[0]");
    assert!(m.contains("state outcome"), "{m}");
    let m = refused(
        &with(
            "kind = \"kitagawa\"\nof = \"main_risk\"",
            "kind = \"kitagawa\"\nof = \"occupancy\"",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.decomposition.of");
    let m = refused(
        &with("extends = \"inhaler\"", "extends = \"inhaler_wide\""),
        Kind::Spec,
    );
    starts(&m, "markers.inhaler_wide.extends");
    assert!(m.contains("cycle"), "{m}");
    starts(
        &refused(&with("\"R03AC02\"", "\"R3AC02\""), Kind::Spec),
        "markers.inhaler.atc_exclude[0]",
    );
    let costs = with(
        "[inference]",
        "[estimands.costs]\nkind = \"mean_difference\"\noutcomes = [\"care_costs\"]\n\n[inference]",
    );
    assert!(refused(&costs, Kind::Spec).contains("\"care_costs\" is not enabled"));
}

#[test]
fn an_estimand_kind_is_read_with_its_own_parameters() {
    starts(
        &refused(&with("k = 4", "k = 4\nreplicates = 3"), Kind::Spec),
        "estimands.sequences.replicates",
    );
    starts(
        &refused(
            &with("kind = \"e_value\"", "kind = \"e_values\""),
            Kind::Spec,
        ),
        "estimands.robustness.kind",
    );
    let m = refused(
        &with("kind = \"markov_test\"", "kind = \"event_study_did\""),
        Kind::Unsupported,
    );
    assert!(m.contains("not specified yet"), "{m}");
}

#[test]
fn design_rules_are_checked() {
    starts(
        &refused(&with("seed = 4242\n", ""), Kind::Spec),
        "comparison.seed",
    );
    starts(
        &refused(&with("min_ratio = 1", "min_ratio = 6"), Kind::Spec),
        "comparison.min_ratio",
    );
    starts(
        &refused(
            &with("fallbacks = [4, 2]", "fallbacks = [2, 4]"),
            Kind::Spec,
        ),
        "comparison.fallbacks",
    );
    starts(
        &refused(&with("level = 0.9", "level = 90"), Kind::Spec),
        "inference.level",
    );
    starts(
        &refused(
            &with(
                "competing = [\"death\"]",
                "competing = [\"death\", \"emigration\"]",
            ),
            Kind::Spec,
        ),
        "time.censoring",
    );
    starts(
        &refused(&with("end_age = 16", "end_age = 6"), Kind::Spec),
        "exposure.window.start_age",
    );
}

#[test]
fn an_arm_changes_existing_design_keys_into_a_valid_specification() {
    let arm = "set = { \"exposure.contact_types\" = \"inpatient\" }";
    let m = refused(
        &with(arm, "set = { \"exposure.contact_type\" = \"inpatient\" }"),
        Kind::Spec,
    );
    starts(&m, "arms.inpatient_only");
    assert!(
        m.contains("exposure.contact_type") && m.contains("unknown field"),
        "{m}"
    );
    let m = refused(
        &with(arm, "set = { \"exposure.contact_types\" = \"outpatient\" }"),
        Kind::Spec,
    );
    assert!(m.contains("exposure.contact_types"), "{m}");
    starts(
        &refused(
            &with(arm, "set = { \"exposures.contact_types\" = \"inpatient\" }"),
            Kind::Spec,
        ),
        "arms.inpatient_only.set.\"exposures.contact_types\"",
    );
    assert!(
        refused(&with(arm, "set = { \"study.name\" = \"x\" }"), Kind::Spec).contains("not [study]")
    );
    starts(
        &refused(
            &with(
                "estimands = [\"earnings_gap\"]",
                "estimands = [\"earnings\"]",
            ),
            Kind::Spec,
        ),
        "arms.weighted_earnings.estimands[0]",
    );
    let m = refused(
        &with(
            "set = { \"comparison.design\" = \"standardised\" }",
            "set = { \"time.end\" = 24 }",
        ),
        Kind::Spec,
    );
    starts(&m, "arms.standardised");
    assert!(m.contains("outside the time axis"), "{m}");
}
