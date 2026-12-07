//! The specification reader on an invented example that uses every part of
//! the schema, and on copies of it with one fault each.

use epistat_bindings::Kind;
use epistat_bindings::spec::{
    self, AgeRule, Allocation, ArmEstimands, Builder, BuilderOptions, Design, EnrolmentReference,
    Estimand, Gaps, Index, LastYear, Lookback, Residual, Socio13Options, StartAge, StudentCode,
};

const EXAMPLE: &str = include_str!("data/example.toml");
const EXAMPLE_V0_1: &str = include_str!("data/example_v0_1.toml");
const EXAMPLE_V0_2: &str = include_str!("data/example_v0_2.toml");
const EXAMPLE_V0_3: &str = include_str!("data/example_v0_3.toml");
const EXAMPLE_V0_4: &str = include_str!("data/example_v0_4.toml");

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
    assert_eq!(s.version.to_string(), "0.5");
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
    assert_eq!(s.outcomes.len(), 7);
    assert_eq!(s.estimands.len(), 16);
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
    assert_eq!(kinds.len(), 15, "{kinds:?}");
    let mut builders: Vec<Builder> = s.outcomes.values().map(|o| o.builder).collect();
    builders.sort_unstable();
    builders.dedup();
    assert_eq!(builders.len(), 6);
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
    assert_eq!(s.arm_estimands("any_age").unwrap().len(), 16);
    let none = with(
        "scales = [\"difference\", \"ratio\"]\nheadline = true",
        "scales = [\"difference\", \"ratio\"]",
    )
    .replace(
        "also = [\"time_in_state\"]\nheadline = true",
        "also = [\"time_in_state\"]",
    );
    starts(&refused(&none, Kind::Spec), "arms.inpatient_only.estimands");
}

/// The example as version 0.0: without the keys versions 0.1 and 0.2 added.
fn version_0_0() -> String {
    let start = EXAMPLE_V0_1.find("# Options for every outcome").unwrap();
    let end = EXAMPLE_V0_1.find("[outcomes.school_completion]").unwrap();
    let mut text = format!("{}{}", &EXAMPLE_V0_1[..start], &EXAMPLE_V0_1[end..]);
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
        "scales = [\"difference\", \"ratio\"]",
        "scales = [\"difference\", \"ratio\"]\nheadline = true",
    );
    starts(
        &refused(&with_headline, Kind::Spec),
        "estimands.main_risk.headline",
    );
}

#[test]
fn version_0_1_reads_without_the_keys_of_0_2() {
    let s = spec::read(EXAMPLE_V0_1).unwrap();
    assert_eq!(s.version.to_string(), "0.1");
    assert!(s.time.curve_grid.is_none());
    let Estimand::MeanDifference(gap) = &s.estimands["earnings_gap"] else {
        panic!("earnings_gap is a mean difference");
    };
    assert_eq!(gap.statistics.len(), 4, "the mean and the quartiles");
    assert!(gap.profile_ages.is_none() && !gap.cumulative);
    // Before version 0.2 a rank set may leave its column unnamed.
    let unnamed = EXAMPLE_V0_1.replacen("by = \"region\"\n", "", 1);
    let s = spec::read(&unnamed).unwrap();
    let Estimand::RankSets(ranks) = &s.estimands["ranks"] else {
        panic!("ranks is a rank set");
    };
    assert!(ranks.by.is_none());
    let calls = epistat_bindings::plan::plan(&s, None).unwrap();
    let call = calls.iter().find(|c| c.estimand == "ranks").unwrap();
    assert!(!call.runs && call.note.as_deref().unwrap().contains("`by`"));
}

/// The example with its version set to 0.1.
fn as_version_0_1() -> String {
    EXAMPLE_V0_3.replacen("version = \"0.3\"", "version = \"0.1\"", 1)
}

#[test]
fn a_key_of_version_0_2_is_refused_in_an_older_file() {
    // The example as 0.1 is refused at its first key of 0.2, and without it
    // at the next.
    let as_0_1 = as_version_0_1();
    starts(&refused(&as_0_1, Kind::Spec), "time.curve_grid");
    let without_grid = as_0_1.replace("curve_grid = { from = 16, to = 26, step = 2 }\n", "");
    starts(
        &refused(&without_grid, Kind::Spec),
        "markers.condition_marker.kind",
    );
    let only = |keep: &str| -> String {
        // The 0.1 example with one key of 0.2 added.
        EXAMPLE_V0_1.replacen("[inference]", &format!("{keep}\n\n[inference]"), 1)
    };
    for (added, path) in [
        (
            "[estimands.sexes]\nkind = \"heterogeneity\"\nof = \"main_risk\"\nby = \"sex\"\n\
             low = \"a\"\nhigh = \"b\"\nscales = [\"difference\"]",
            "estimands.sexes.kind",
        ),
        (
            "[estimands.mix]\nkind = \"equity\"\nof = \"main_risk\"\nby = [\"region\"]\n\
             mix = \"group\"\nmin_level_exposed = 1\nmin_group_exposed = 1",
            "estimands.mix.kind",
        ),
        (
            "[estimands.profile]\nkind = \"mean_difference\"\noutcomes = [\"earnings\"]\n\
             cumulative = true",
            "estimands.profile.cumulative",
        ),
        (
            "[estimands.absence]\nkind = \"school_absence\"\nby = [\"region\"]\ngrades = [6]\n\
             coverage_percent = 50\nmin_active_days = 1\nrequire_all_grades = true\n\
             thresholds_percent = [10]\nband_cuts_percent = [5]\nmark_cuts = [4]\n\
             completion_ages = [20]",
            "estimands.absence.by",
        ),
    ] {
        let m = refused(&only(added), Kind::Spec);
        starts(&m, path);
        assert!(m.contains("needs specification version 0.2"), "{m}");
    }
}

#[test]
fn the_keys_of_version_0_2_are_read() {
    let s = spec::read(EXAMPLE).unwrap();
    let grid = s.time.curve_grid.unwrap();
    assert_eq!(grid.points(), [16.0, 18.0, 20.0, 22.0, 24.0, 26.0]);
    let marker = &s.markers["condition_marker"];
    assert_eq!(marker.categories[1].name, "eczema");
    assert_eq!(marker.otherwise.as_deref(), Some("neither"));
    let Estimand::RankSets(ranks) = &s.estimands["ranks"] else {
        panic!("ranks is a rank set");
    };
    assert_eq!(ranks.by.as_deref(), Some("region"));
    assert_eq!(ranks.states["active"], ["studying", "working"]);
    let Estimand::Heterogeneity(by_sex) = &s.estimands["by_sex"] else {
        panic!("by_sex is a heterogeneity");
    };
    assert_eq!(
        (by_sex.low.as_str(), by_sex.high.as_str()),
        ("girls", "boys")
    );
    let Estimand::Equity(gradient) = &s.estimands["gradient"] else {
        panic!("gradient is an equity");
    };
    assert_eq!(gradient.reference["region"], "north");
    assert_eq!(gradient.mix, "condition_marker");
}

#[test]
fn the_rules_of_version_0_2_are_checked() {
    let cases: [(&str, &str, &str); 16] = [
        ("step = 2 }", "step = 3 }", "time.curve_grid"),
        ("to = 26, step", "to = 28, step", "time.curve_grid.to"),
        (
            "{ name = \"eczema\", icd10 = [\"L20\"] }",
            "{ name = \"eczema\", icd10 = [\"20L\"] }",
            "markers.condition_marker.categories[1].icd10[0]",
        ),
        (
            "{ name = \"eczema\",",
            "{ name = \"asthma\",",
            "markers.condition_marker.categories[1].name",
        ),
        (
            "otherwise = \"neither\"",
            "otherwise = \"asthma\"",
            "markers.condition_marker.otherwise",
        ),
        (
            "diagnosis_positions = [\"action\", \"secondary\"]\n",
            "diagnosis_positions = [\"action\", \"secondary\"]\nmin_dispensings = 2\n",
            "markers.condition_marker.min_dispensings",
        ),
        (
            "statistics = [\"mean\", \"median\"]",
            "statistics = [\"median\"]",
            "estimands.earnings_gap.statistics",
        ),
        (
            "profile_ages = { from = 18, to = 24 }",
            "profile_ages = { from = 18, to = 24.5 }",
            "estimands.earnings_gap.profile_ages",
        ),
        (
            "profile_ages = { from = 18, to = 24 }",
            "profile_ages = { from = 18, to = 30 }",
            "estimands.earnings_gap.profile_ages",
        ),
        (
            "high = \"boys\"",
            "high = \"girls\"",
            "estimands.by_sex.high",
        ),
        (
            "outcomes = [\"school_completion\"]\nby = \"sex\"",
            "outcomes = [\"activity\"]\nby = \"sex\"",
            "estimands.by_sex.outcomes[0]",
        ),
        (
            "reference = { region = \"north\" }",
            "reference = { sex = \"girls\" }",
            "estimands.gradient.reference.sex",
        ),
        (
            "mix = \"condition_marker\"",
            "mix = \"region\"",
            "estimands.gradient.by[0]",
        ),
        (
            "idle_any = [\"idle\"], active",
            "idle_any = [\"resting\"], active",
            "estimands.ranks.states.idle_any[0]",
        ),
        (
            "\"working\"] }\nages = [20, 22]",
            "\"working\"] }\nages = [20, 40]",
            "estimands.ranks.ages",
        ),
        (
            "outcomes = [\"school_completion\", \"activity\"]",
            "outcomes = [\"school_completion\"]",
            "estimands.ranks.states",
        ),
    ];
    for (from, to, path) in cases {
        starts(&refused(&with(from, to), Kind::Spec), path);
    }
    let no_ratio = with(
        "scales = [\"difference\", \"ratio\"]\nheadline = true",
        "scales = [\"difference\"]\nheadline = true",
    );
    let m = refused(&no_ratio, Kind::Spec);
    starts(&m, "estimands.robustness.of");
    assert!(m.contains("ratio scale"), "{m}");
    let unnamed = with("by = \"region\"\nstates", "states");
    let m = refused(&unnamed, Kind::Spec);
    starts(&m, "estimands.ranks.by");
    assert!(m.contains("required from specification version 0.2"), "{m}");
}

#[test]
fn the_json_form_carries_the_values() {
    let s = spec::read(EXAMPLE).unwrap();
    let json: serde_json::Value = serde_json::from_str(&s.to_json()).unwrap();
    assert_eq!(json["version"], "0.5");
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
    let m = refused(&with("version = \"0.5\"", "version = \"1\""), Kind::Spec);
    starts(&m, "spec.version");
    assert!(
        m.contains("reads major version 0 up to minor version 10"),
        "{m}"
    );
    starts(
        &refused(&with("version = \"0.5\"", "version = \"0.11\""), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("version = \"0.5\"", "version = \"zero\""), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("version = \"0.5\"", "version = 0"), Kind::Spec),
        "spec.version",
    );
    starts(
        &refused(&with("[spec]\nversion = \"0.5\"\n", ""), Kind::Spec),
        "spec.version",
    );
}

#[test]
fn ages_that_fan_out_a_generic_estimand_need_version_0_6() {
    let section =
        "\n[estimands.shares]\nkind = \"mean_contrasts\"\nvalues = [\"y\"]\nages = [25.0, 30.0]\n";
    let m = refused(&format!("{EXAMPLE}{section}"), Kind::Spec);
    starts(&m, "estimands.shares.ages");
    assert!(m.contains("needs specification version 0.6"), "{m}");
    let text = format!(
        "{}{section}",
        with("version = \"0.5\"", "version = \"0.6\"")
    );
    let calls = epistat_bindings::plan(&spec::read(&text).unwrap(), None).unwrap();
    let ages: Vec<Option<f64>> = calls
        .iter()
        .filter(|c| c.estimand == "shares")
        .map(|c| c.reporting_age)
        .collect();
    assert_eq!(ages, [Some(25.0), Some(30.0)]);
    // A kind that takes ages itself is given them, in any version.
    let ratio = "\n[estimands.ratio_only]\nkind = \"risk_ratio\"\nages = [18.0]\n";
    assert!(spec::read(&format!("{EXAMPLE}{ratio}")).is_ok());
}

/// The example as version 0.7 with `section` added.
fn as_version_0_7(section: &str) -> String {
    format!(
        "{}\n{section}",
        with("version = \"0.5\"", "version = \"0.7\"")
    )
}

#[test]
fn the_keys_of_version_0_7_are_refused_in_an_older_file() {
    let samples = "[estimands.checks]\nkind = \"risk_difference\"\n\
                   outcomes = [\"school_completion\"]\n";
    let mix = "[estimands.mix]\nkind = \"equity\"\nof = \"main_risk\"\nby = [\"region\"]\n\
               mix = \"cause\"\nmin_level_exposed = 5\nmin_group_exposed = 2\n";
    let means = "[estimands.fixed]\nkind = \"mean_difference\"\noutcomes = [\"earnings\"]\n";
    let two_levels = "[estimands.runs]\nkind = \"heterogeneity\"\nof = \"main_risk\"\n\
                      by = \"run\"\nlow = \"a\"\nhigh = \"b\"\nscales = [\"difference\"]\n";
    for (section, key, value) in [
        (samples, "checks.ages", "ages = [20]"),
        (samples, "checks.slice", "slice = \"check:{label}\""),
        (samples, "checks.samples", "samples = [\"resident\"]"),
        (mix, "mix.outcomes", "outcomes = [\"school_completion\"]"),
        (mix, "mix.ages", "ages = [20]"),
        (means, "fixed.ages", "ages = [20]"),
        (means, "fixed.slice", "slice = \"fixed:{label}\""),
        (two_levels, "runs.own_weights", "own_weights = true"),
        (two_levels, "runs.slice", "slice = \"runs:{label}\""),
    ] {
        let section = format!("{section}{value}\n");
        let m = refused(&format!("{EXAMPLE}\n{section}"), Kind::Spec);
        starts(&m, &format!("estimands.{key}"));
        assert!(m.contains("needs specification version 0.7"), "{m}");
        assert!(spec::read(&as_version_0_7(&section)).is_ok(), "{section}");
    }
}

#[test]
fn the_rules_of_version_0_7_are_checked() {
    let risk = "[estimands.checks]\nkind = \"risk_difference\"\n";
    let one = "outcomes = [\"school_completion\"]\n";
    let two = "outcomes = [\"school_completion\", \"first_idle_year\"]\n";
    let refining = "of = \"main_risk\"\nby = [\"sex\", \"region\"]\n";
    for (rest, value, key) in [
        (one, "ages = [20, 20]", "ages[1]"),
        (one, "ages = [40]", "ages"),
        (one, "samples = [\"a\", \"a\"]", "samples[1]"),
        (one, "samples = [\"\"]", "samples[0]"),
        (one, "samples = [\"a\"]\nby = [\"sex\"]", "samples"),
        (one, "samples = [\"a\"]\nscales = [\"ratio\"]", "samples"),
        (refining, "samples = [\"a\"]", "samples"),
        (one, "slice = \"\"", "slice"),
        (one, "slice = \"check:{sample}\"", "slice"),
        (one, "slice = \"check\"\nscales = [\"ratio\"]", "slice"),
        (two, "slice = \"check\"", "slice"),
        (refining, "slice = \"check:{axis}\"", "slice"),
        (refining, "slice = \"check:{label}\"", "slice"),
        (
            refining,
            "slice = \"check:{axis}:{label}\"\ninteraction = true",
            "slice",
        ),
    ] {
        let m = refused(
            &as_version_0_7(&format!("{risk}{rest}{value}\n")),
            Kind::Spec,
        );
        starts(&m, &format!("estimands.checks.{key}"));
    }
    let two_levels = "[estimands.runs]\nkind = \"heterogeneity\"\nof = \"main_risk\"\n\
                      by = \"run\"\nlow = \"a\"\nhigh = \"b\"\nscales = [\"difference\"]\n";
    for slice in ["", "runs:{level}", "runs"] {
        let m = refused(
            &as_version_0_7(&format!("{two_levels}slice = \"{slice}\"\n")),
            Kind::Spec,
        );
        starts(&m, "estimands.runs.slice");
    }
    let mix = "[estimands.mix]\nkind = \"equity\"\nof = \"main_risk\"\nby = [\"region\"]\n\
               mix = \"cause\"\nmin_level_exposed = 5\nmin_group_exposed = 2\n";
    for (value, key) in [
        ("outcomes = [\"earnings\"]", "outcomes[0]"),
        ("outcomes = [\"activity\"]", "states"),
        ("ages = [20, 20]", "ages[1]"),
        ("ages = [40]", "ages"),
    ] {
        let m = refused(&as_version_0_7(&format!("{mix}{value}\n")), Kind::Spec);
        starts(&m, &format!("estimands.mix.{key}"));
    }
    let means = "[estimands.fixed]\nkind = \"mean_difference\"\noutcomes = [\"earnings\"]\n";
    for (value, key) in [
        ("ages = [20, 20]", "ages[1]"),
        ("ages = [20]\nprofile_ages = { from = 20, to = 24 }", "ages"),
        ("slice = \"fixed\"", "slice"),
        ("slice = \"fixed:{label}:{axis}\"", "slice"),
        (
            "slice = \"fixed:{label}\"\nmargins = [\"any_wage\"]",
            "slice",
        ),
    ] {
        let m = refused(&as_version_0_7(&format!("{means}{value}\n")), Kind::Spec);
        starts(&m, &format!("estimands.fixed.{key}"));
    }
}

/// The example as version 0.8 with `section` added.
fn as_version_0_8(section: &str) -> String {
    format!(
        "{}\n{section}",
        with("version = \"0.5\"", "version = \"0.8\"")
    )
}

const FINER: &str = "[estimands.finer]\nkind = \"state_occupation\"\noutcomes = [\"activity\"]\n\
                     also = [\"time_in_state\"]\n";
const SPLIT: &str = "[estimands.split]\nkind = \"kitagawa\"\noutcomes = [\"school_completion\"]\n";

#[test]
fn the_keys_of_version_0_8_are_refused_in_an_older_file() {
    let by_column = format!("{SPLIT}age = 20\n");
    let by_age = format!("{SPLIT}mediator = \"activity\"\nmediator_age = 18\n");
    for (section, key, value) in [
        (FINER, "finer.ages", "ages = [20]"),
        (FINER, "finer.slice", "slice = \"finer\""),
        (
            FINER,
            "finer.time_in_state_slice",
            "time_in_state_slice = \"years\"",
        ),
        (
            &by_column,
            "split.mediator_columns",
            "mediator_columns = [\"marks\"]",
        ),
        (&by_age, "split.ages", "ages = [20, 24]"),
    ] {
        let section = format!("{section}{value}\n");
        let m = refused(&as_version_0_7(&section), Kind::Spec);
        starts(&m, &format!("estimands.{key}"));
        assert!(m.contains("needs specification version 0.8"), "{m}");
        assert!(spec::read(&as_version_0_8(&section)).is_ok(), "{section}");
    }
}

#[test]
fn the_rules_of_version_0_8_are_checked() {
    for (section, value, key) in [
        (FINER, "ages = [40]", "finer.ages"),
        (FINER, "ages = [20, 20]", "finer.ages[1]"),
        (FINER, "slice = \"finer:{label}\"", "finer.slice"),
        (
            SPLIT,
            "age = 20\nages = [24]\nmediator_columns = [\"marks\"]",
            "split.ages",
        ),
        (
            SPLIT,
            "age = 20\nmediator = \"activity\"\nmediator_columns = [\"marks\"]",
            "split.mediator_columns",
        ),
        (
            SPLIT,
            "age = 20\nmediator_columns = [\"marks\", \"marks\"]",
            "split.mediator_columns[1]",
        ),
    ] {
        let m = refused(&as_version_0_8(&format!("{section}{value}\n")), Kind::Spec);
        starts(&m, &format!("estimands.{key}"));
    }
    let both = FINER.replace("[\"activity\"]", "[\"activity\", \"weekly_activity\"]");
    let m = refused(
        &as_version_0_8(&format!("{both}slice = \"finer\"\n")),
        Kind::Spec,
    );
    starts(&m, "estimands.finer.slice");
    let alone = FINER.replace("also = [\"time_in_state\"]\n", "");
    let m = refused(
        &as_version_0_8(&format!("{alone}time_in_state_slice = \"years\"\n")),
        Kind::Spec,
    );
    starts(&m, "estimands.finer.time_in_state_slice");
}

#[test]
fn exits_are_an_event_builder_from_version_0_7() {
    let exit = "[outcomes.death]\nkind = \"event\"\nbuilder = \"population.exits\"\n\
                event = \"death\"\nreported_at = [24]\nrole = \"secondary\"\n";
    let m = refused(&format!("{EXAMPLE}\n{exit}"), Kind::Spec);
    starts(&m, "outcomes.death.builder");
    assert!(m.contains("needs specification version 0.7"), "{m}");
    assert!(spec::read(&as_version_0_7(exit)).is_ok());
    let state = exit
        .replace("\"event\"", "\"state\"")
        .replace("event = \"death\"", "states = [\"dead\"]");
    starts(
        &refused(&as_version_0_7(&state), Kind::Spec),
        "outcomes.death.kind",
    );
    starts(
        &refused(
            &as_version_0_7(&format!("{exit}causes = [\"C\"]\n")),
            Kind::Spec,
        ),
        "outcomes.death.causes",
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
            "outcomes = [\"school_completion\", \"activity\"]\nreplicates = 50",
            "outcomes = [\"completion\", \"activity\"]\nreplicates = 50",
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
            "kind = \"e_value\"\nof = \"main_risk\"",
            "kind = \"e_value\"\nof = \"occupancy\"",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.robustness.of");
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

#[test]
fn version_0_2_reads_without_the_keys_of_0_3() {
    let s = spec::read(EXAMPLE_V0_2).unwrap();
    assert_eq!(s.version.to_string(), "0.2");
    let Estimand::Kitagawa(decomposition) = &s.estimands["decomposition"] else {
        panic!("decomposition is a kitagawa");
    };
    assert_eq!(decomposition.of.as_deref(), Some("main_risk"));
    // Without the keys of 0.3 these four are planned as calls that do not run.
    let calls = epistat_bindings::plan::plan(&s, None).unwrap();
    for name in ["markov", "decomposition", "siblings", "placebo"] {
        let of: Vec<_> = calls.iter().filter(|c| c.estimand == name).collect();
        assert_eq!(of.len(), 1, "{name}");
        assert!(!of[0].runs, "{name}");
        assert!(
            of[0].note.as_deref().unwrap().contains("version 0.3"),
            "{name}"
        );
    }
}

#[test]
fn a_key_of_version_0_3_is_refused_in_an_older_file() {
    let as_0_2 = EXAMPLE_V0_3.replacen("version = \"0.3\"", "version = \"0.2\"", 1);
    let m = refused(&as_0_2, Kind::Spec);
    starts(&m, "estimands.decomposition.outcomes");
    assert!(m.contains("needs specification version 0.3"), "{m}");
    let only = |keep: &str| -> String {
        // The 0.2 example with one key of 0.3 added.
        EXAMPLE_V0_2.replacen("[inference]", &format!("{keep}\n\n[inference]"), 1)
    };
    for (added, path) in [
        (
            "[estimands.test]\nkind = \"markov_test\"\noutcomes = [\"activity\"]\n\
             replicates = 9\nlandmarks = [18]",
            "estimands.test.landmarks",
        ),
        (
            "[estimands.split]\nkind = \"kitagawa\"\noutcomes = [\"earnings\"]",
            "estimands.split.outcomes",
        ),
        (
            "[estimands.fe]\nkind = \"within_family\"\nof = \"main_risk\"\nreplicates = 9",
            "estimands.fe.replicates",
        ),
        (
            "[estimands.nc]\nkind = \"negative_control\"\n\
             exposure_ages = { from = 17, to = 20 }\nbirth_years = { from = 1988 }\n\
             measure = \"ninth_grade_marks\"\nvalues = [\"mark\"]",
            "estimands.nc.values",
        ),
    ] {
        let m = refused(&only(added), Kind::Spec);
        starts(&m, path);
        assert!(m.contains("needs specification version 0.3"), "{m}");
    }
}

#[test]
fn the_gaps_of_a_state_outcome_are_a_key_of_version_0_4() {
    let s = spec::read(EXAMPLE).unwrap();
    assert_eq!(s.outcomes["activity"].gaps, Some(Gaps::DelayedEntry));
    assert_eq!(s.outcomes["weekly_activity"].gaps, None);
    let calls = epistat_bindings::plan::plan(&s, None).unwrap();
    let gaps = |label: &str| {
        calls
            .iter()
            .find(|c| c.kind == "state_occupation" && c.label.as_deref() == Some(label))
            .unwrap()
            .params
            .as_ref()
            .unwrap()
            .get("gaps")
            .cloned()
    };
    assert_eq!(
        gaps("activity"),
        Some(toml::Value::String("delayed_entry".into()))
    );
    assert_eq!(gaps("weekly_activity"), None, "absent, the call refuses");
    let m = refused(
        &EXAMPLE_V0_4.replacen("version = \"0.4\"", "version = \"0.3\"", 1),
        Kind::Spec,
    );
    starts(&m, "outcomes.activity.gaps");
    assert!(m.contains("needs specification version 0.4"), "{m}");
    let on_an_amount = with(
        "full_years_only = false\n",
        "full_years_only = false\ngaps = \"refuse\"\n",
    );
    starts(
        &refused(&on_an_amount, Kind::Spec),
        "outcomes.earnings.gaps",
    );
    let unknown = with("gaps = \"delayed_entry\"", "gaps = \"bridge\"");
    starts(&refused(&unknown, Kind::Spec), "outcomes.activity.gaps");
}

#[test]
fn the_keys_of_version_0_3_are_read() {
    let s = spec::read(EXAMPLE).unwrap();
    let Estimand::MarkovTest(markov) = &s.estimands["markov"] else {
        panic!("markov is a markov_test");
    };
    assert_eq!(markov.transitions["activity"][1], ["idle", "working"]);
    assert_eq!(markov.landmarks, [18.0, 20.0]);
    let Estimand::Kitagawa(decomposition) = &s.estimands["decomposition"] else {
        panic!("decomposition is a kitagawa");
    };
    assert_eq!(decomposition.mediator.as_deref(), Some("activity"));
    assert_eq!(
        (decomposition.age, decomposition.mediator_age),
        (Some(24.0), Some(18.0))
    );
    let Estimand::WithinFamily(siblings) = &s.estimands["siblings"] else {
        panic!("siblings is a within_family");
    };
    assert_eq!(siblings.specifications.len(), 4);
    assert!(siblings.specifications[2].pooled);
    assert_eq!(siblings.specifications[1].terms, ["birth_year"]);
    let Estimand::NegativeControl(placebo) = &s.estimands["placebo"] else {
        panic!("placebo is a negative_control");
    };
    assert_eq!(placebo.pools["late"], ["eczema", "neither"]);
    assert_eq!(placebo.contrasts["late_minus_early"], ["late", "early"]);
}

#[test]
fn the_rules_of_version_0_3_are_checked() {
    let cases: [(&str, &str, &str); 14] = [
        (
            "[\"idle\", \"working\"]] }",
            "[\"idle\", \"resting\"]] }",
            "estimands.markov.transitions.activity[1]",
        ),
        (
            "[\"idle\", \"working\"]] }",
            "[\"idle\", \"idle\"]] }",
            "estimands.markov.transitions.activity[1]",
        ),
        (
            "transitions = { activity =",
            "transitions = { weekly_activity =",
            "estimands.markov.transitions",
        ),
        (
            "landmarks = [18, 20]",
            "landmarks = [18, 30]",
            "estimands.markov.landmarks",
        ),
        (
            "mediator = \"activity\"",
            "mediator = \"earnings\"",
            "estimands.decomposition.mediator",
        ),
        (
            "mediator_age = 18",
            "mediator_age = 25",
            "estimands.decomposition.mediator_age",
        ),
        (
            "states = { on_benefit = [\"on_benefit\"] }\n",
            "states = { on_benefit = [\"on_benefit\"] }\nof = \"main_risk\"\n",
            "estimands.decomposition.of",
        ),
        (
            "measures = [\"wage_income\"]\nindicators",
            "measures = [\"hospital\"]\nindicators",
            "estimands.siblings.measures[0]",
        ),
        (
            "{ name = \"adjusted_pooled\"",
            "{ name = \"adjusted\"",
            "estimands.siblings.specifications[2].name",
        ),
        (
            "{ name = \"adjusted\", terms = [\"birth_year\"] }",
            "{ name = \"adjusted\", terms = [\"exposed\"] }",
            "estimands.siblings.specifications[1].terms[0]",
        ),
        (
            "ages = [20, 22]\nspecifications",
            "ages = []\nspecifications",
            "estimands.siblings.ages",
        ),
        (
            "late_minus_early = [\"late\", \"early\"]",
            "late_minus_early = [\"late\", \"middle\"]",
            "estimands.placebo.contrasts.late_minus_early",
        ),
        (
            "pools = { early = [\"asthma\"],",
            "pools = { standardised = [\"asthma\"],",
            "estimands.placebo.pools.standardised",
        ),
        (
            "by = \"condition_group\"\nvalues",
            "values",
            "estimands.placebo.by",
        ),
    ];
    for (from, to, path) in cases {
        starts(&refused(&with(from, to), Kind::Spec), path);
    }
}

#[test]
fn the_keys_of_version_0_5_are_read() {
    let s = spec::read(EXAMPLE).unwrap();
    let Estimand::RiskDifference(by_group) = &s.estimands["by_group"] else {
        panic!("by_group is a risk_difference");
    };
    assert_eq!(by_group.interactions[0].by, "region");
    assert_eq!(
        (
            by_group.interactions[0].low.as_str(),
            by_group.interactions[0].high.as_str()
        ),
        ("north", "south")
    );
    let Estimand::WithinFamily(siblings) = &s.estimands["siblings"] else {
        panic!("siblings is a within_family");
    };
    assert_eq!(siblings.indicators["no_wage"].measure, "wage_income");
    assert_eq!(siblings.indicators["no_wage"].at_most, 0.0);
    let kept = &siblings.specifications[3];
    assert_eq!(kept.sample.as_deref(), Some("no_related_case"));
    assert_eq!(kept.values["school_completion"], [22.0]);
    let Estimand::Concordance(agreement) = &s.estimands["agreement"] else {
        panic!("agreement is a concordance");
    };
    assert!(agreement.draws);
    let adequacy = agreement.adequacy.unwrap();
    assert_eq!((adequacy.sensitivity, adequacy.kappa), (0.9, 0.6));
    let definition = agreement.definition.as_ref().unwrap();
    assert_eq!(definition.classifications, ["narrow"]);
    assert_eq!(definition.restrict.as_deref(), Some("born_here"));
    assert!(!definition.draws);
}

#[test]
fn family_income_is_a_builder_of_version_0_5() {
    let s = spec::read(EXAMPLE).unwrap();
    let household = &s.outcomes["household_income"];
    assert_eq!(household.builder, Builder::IncomeFaik);
    let BuilderOptions::Income(options) = &household.options else {
        panic!("income options expected");
    };
    assert_eq!(
        options.allocation,
        Allocation::Weighted,
        "the study's option for this builder, not that of income.ind"
    );
    assert!(options.full_years_only);
    let m = refused(
        &EXAMPLE_V0_4.replacen("builder = \"income.ind\"", "builder = \"income.faik\"", 1),
        Kind::Spec,
    );
    starts(&m, "outcomes.earnings.builder");
    assert!(m.contains("needs specification version 0.5"), "{m}");
    let m = refused(
        &EXAMPLE_V0_4.replacen(
            "[builders.income.ind]",
            "[builders.income.faik]\nfull_years_only = true\n\n[builders.income.ind]",
            1,
        ),
        Kind::Spec,
    );
    starts(&m, "builders.income.faik");
    let m = refused(
        &with(
            "builder = \"income.faik\"\nmeasures",
            "builder = \"income.faik\"\nstates = [\"a\"]\nmeasures",
        )
        .replacen(
            "kind = \"amount\"\nbuilder = \"income.faik\"",
            "kind = \"state\"\nbuilder = \"income.faik\"",
            1,
        ),
        Kind::Spec,
    );
    starts(&m, "outcomes.household_income.kind");
}

#[test]
fn version_0_4_reads_and_plans_without_the_keys_of_0_5() {
    let s = spec::read(EXAMPLE_V0_4).unwrap();
    assert_eq!(s.version.to_string(), "0.4");
    let calls = epistat_bindings::plan::plan(&s, None).unwrap();
    let count = |name: &str| calls.iter().filter(|c| c.estimand == name).count();
    assert_eq!(count("by_group"), 8);
    assert_eq!(count("siblings"), 18);
    assert_eq!(count("agreement"), 1);
}

#[test]
fn a_key_of_version_0_5_is_refused_in_an_older_file() {
    let as_0_4 = with("version = \"0.5\"", "version = \"0.4\"");
    let m = refused(&as_0_4, Kind::Spec);
    assert!(m.contains("needs specification version 0.5"), "{m}");
    let only = |keep: &str| -> String {
        // The 0.4 example with one key of 0.5 added.
        EXAMPLE_V0_4.replacen("[inference]", &format!("{keep}\n\n[inference]"), 1)
    };
    for (added, path) in [
        (
            "[estimands.pair]\nkind = \"risk_difference\"\nof = \"main_risk\"\n\
             by = [\"sex\"]\ninteractions = [{ by = \"sex\", low = \"a\", high = \"b\" }]",
            "estimands.pair.interactions",
        ),
        (
            "[estimands.fe]\nkind = \"within_family\"\noutcomes = [\"earnings\"]\n\
             ages = [20]\nspecifications = [{ name = \"m\" }]\n\
             indicators = { none = { measure = \"wage_income\", at_most = 0 } }",
            "estimands.fe.indicators",
        ),
        (
            "[estimands.fe]\nkind = \"within_family\"\noutcomes = [\"earnings\"]\n\
             ages = [20]\nspecifications = [{ name = \"m\" }, { name = \"n\", sample = \"s\" }]",
            "estimands.fe.specifications[1].sample",
        ),
        (
            "[estimands.fe]\nkind = \"within_family\"\noutcomes = [\"earnings\"]\n\
             ages = [20]\nspecifications = [{ name = \"m\", values = { wage_income = [20] } }]",
            "estimands.fe.specifications[0].values",
        ),
        (
            "[estimands.agree]\nkind = \"concordance\"\nbirth_years = { from = 1990 }\n\
             replicates = 9\ndraws = true",
            "estimands.agree.draws",
        ),
        (
            "[estimands.agree]\nkind = \"concordance\"\nbirth_years = { from = 1990 }\n\
             replicates = 9\nadequacy = { sensitivity = 0.9, kappa = 0.8 }",
            "estimands.agree.adequacy",
        ),
        (
            "[estimands.agree]\nkind = \"concordance\"\nbirth_years = { from = 1990 }\n\
             replicates = 9\ndefinition = { classifications = [\"x\"] }",
            "estimands.agree.definition",
        ),
    ] {
        let m = refused(&only(added), Kind::Spec);
        starts(&m, path);
        assert!(m.contains("needs specification version 0.5"), "{m}");
    }
}

#[test]
fn the_keys_of_version_0_5_are_checked() {
    let interactions = "interactions = [{ by = \"region\", low = \"north\", high = \"south\" }]";
    for (to, path, says) in [
        (
            "interactions = [{ by = \"school\", low = \"north\", high = \"south\" }]",
            "estimands.by_group.interactions[0].by",
            "not an axis of by",
        ),
        (
            "interactions = [{ by = \"region\", low = \"north\", high = \"north\" }]",
            "estimands.by_group.interactions[0].high",
            "also the low level",
        ),
        (
            "interactions = [{ by = \"region\", low = \"north\", high = \"south\" }, \
             { by = \"region\", low = \"north\", high = \"south\" }]",
            "estimands.by_group.interactions[1]",
            "named twice",
        ),
    ] {
        let m = refused(&with(interactions, to), Kind::Spec);
        starts(&m, path);
        assert!(m.contains(says), "{m}");
    }
    let on_outcomes = with(
        "scales = [\"difference\", \"ratio\"]\nheadline = true",
        "scales = [\"difference\", \"ratio\"]\nheadline = true\nby = [\"sex\"]\n\
         interactions = [{ by = \"sex\", low = \"a\", high = \"b\" }]",
    );
    let m = refused(&on_outcomes, Kind::Spec);
    starts(&m, "estimands.main_risk.interactions");
    assert!(m.contains("refines no estimand"), "{m}");

    let indicator = "no_wage = { measure = \"wage_income\", at_most = 0 }";
    let m = refused(
        &with(
            indicator,
            "no_wage = { measure = \"hospital\", at_most = 0 }",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.siblings.indicators.no_wage.measure");
    let m = refused(
        &with(
            indicator,
            "idle_any = { measure = \"wage_income\", at_most = 0 }",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.siblings");
    assert!(m.contains("two values are named \"idle_any\""), "{m}");
    let m = refused(
        &with(
            indicator,
            "no_wage = { measure = \"wage_income\", at_most = nan }",
        ),
        Kind::Spec,
    );
    starts(&m, "estimands.siblings.indicators.no_wage.at_most");

    let values = "values = { school_completion = [22] }";
    let m = refused(&with(values, "values = { schooling = [22] }"), Kind::Spec);
    starts(&m, "estimands.siblings.specifications[3].values.schooling");
    assert!(m.contains("not a value of the estimand"), "{m}");
    let m = refused(
        &with(values, "values = { school_completion = [21] }"),
        Kind::Spec,
    );
    starts(
        &m,
        "estimands.siblings.specifications[3].values.school_completion[0]",
    );
    let m = refused(&with(values, "values = { no_wage = [] }"), Kind::Spec);
    starts(&m, "estimands.siblings.specifications[3].values.no_wage");
    let m = refused(
        &with("sample = \"no_related_case\"", "sample = \" \""),
        Kind::Spec,
    );
    starts(&m, "estimands.siblings.specifications[3].sample");

    let adequacy = "adequacy = { sensitivity = 0.9, kappa = 0.6 }";
    starts(
        &refused(
            &with(adequacy, "adequacy = { sensitivity = 1.2, kappa = 0.6 }"),
            Kind::Spec,
        ),
        "estimands.agreement.adequacy.sensitivity",
    );
    starts(
        &refused(
            &with(adequacy, "adequacy = { sensitivity = 0.9, kappa = -2 }"),
            Kind::Spec,
        ),
        "estimands.agreement.adequacy.kappa",
    );
    let definition = "definition = { classifications = [\"narrow\"], restrict = \"born_here\" }";
    starts(
        &refused(
            &with(definition, "definition = { classifications = [] }"),
            Kind::Spec,
        ),
        "estimands.agreement.definition.classifications",
    );
    starts(
        &refused(
            &with(
                definition,
                "definition = { classifications = [\"narrow\", \"narrow\"] }",
            ),
            Kind::Spec,
        ),
        "estimands.agreement.definition.classifications[1]",
    );
}
