from src.ingestion.load_dataset import load_dataset
from src.preprocessing.preprocess import preprocess_dataset
from src.analysis.churn_analysis import analyse_churn, format_report, plot_differences
from src.validation.validate_dataset import validate_dataset
from src.validation.validation_report import generate_validation_report, save_validation_report


def main():
    dataset = load_dataset()
    results = validate_dataset(dataset)
    # generate_validation_report(results)
    # save_validation_report(results)

    clean, report = preprocess_dataset(dataset)
    print("\nPreprocessing Report")
    print("-" * 30)
    for key, value in report.items():
        print(f"{key}: {value}")

    rows = analyse_churn(clean)
    print("\nChurn Analysis")
    print(format_report(rows))
    plot_differences(rows, "figures/churn_differences.png")


if __name__ == "__main__":
    main()
