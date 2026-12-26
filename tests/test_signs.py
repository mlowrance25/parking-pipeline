import pandas as pd

from pipeline.signs import sign_counts


def test_filters_categories_and_dedupes(tmp_path):
    path = tmp_path / "s.csv"
    pd.DataFrame({"legend": ["2 HR  PRK", "2 HR PRK", "NPRK STCL", "RPP", "BIKE RACK", None],
                  "sign_category": ["PARKING", "PARKING", "STREET CLEANING", "PARKING:RPP",
                                    "BIKE RACK", "PARKING"]}).to_csv(path, index=False)
    assert sign_counts(path).to_dict() == {"2 HR PRK": 2, "NPRK STCL": 1, "RPP": 1}
    assert "BIKE RACK" in sign_counts(path, categories=("all",)).index
