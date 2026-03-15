"""Great Expectations validation for the prompts dataset."""

import sys
from pathlib import Path

import great_expectations as gx
import pandas as pd


VALID_CATEGORIES = {"portrait", "landscape", "text_rendering", "complex_scene", "abstract"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def validate_prompts(csv_path: str | None = None) -> dict:
    """Validate the prompts CSV using Great Expectations.

    Returns a dict with validation results including success status and details.
    """
    if csv_path is None:
        csv_path = str(Path(__file__).resolve().parent.parent.parent / "data" / "prompts.csv")

    df = pd.read_csv(csv_path)

    context = gx.get_context()

    data_source = context.data_sources.add_pandas("prompts_source")
    data_asset = data_source.add_dataframe_asset(name="prompts_asset")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("prompts_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    # Build expectation suite
    suite = context.suites.add(
        gx.ExpectationSuite(name="prompts_validation")
    )

    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToNotBeNull(column="text")
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="category", value_set=list(VALID_CATEGORIES)
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeInSet(
            column="difficulty", value_set=list(VALID_DIFFICULTIES)
        )
    )
    suite.add_expectation(
        gx.expectations.ExpectColumnValuesToBeUnique(column="text")
    )
    suite.add_expectation(
        gx.expectations.ExpectTableRowCountToBeAtLeast(value=100)
    )

    # Run validation
    validation_definition = context.validation_definitions.add(
        gx.ValidationDefinition(
            name="prompts_validation_def",
            data=batch_definition,
            suite=suite,
        )
    )
    result = validation_definition.run()

    # Extract results
    output = {
        "success": result.success,
        "row_count": len(df),
        "results": [],
    }

    for r in result.results:
        output["results"].append({
            "expectation": r.expectation_config.type,
            "success": r.success,
            "result": {k: v for k, v in (r.result or {}).items() if k in (
                "element_count", "unexpected_count", "observed_value",
                "unexpected_percent", "partial_unexpected_list"
            )},
        })

    return output


if __name__ == "__main__":
    import json

    result = validate_prompts()
    print(json.dumps(result, indent=2, default=str))

    if result["success"]:
        print("\n✓ All validation checks passed!")
    else:
        print("\n✗ Some validation checks failed!")
        sys.exit(1)
