from docx import Document
import pandas as pd

csv_file = r"../results/outputs/reports/test_detailed_segmentation_features_report.csv"

df = pd.read_csv(csv_file)

doc = Document()

doc.add_heading(
    'Detailed Segmentation Features Report',
    level=1
)

table = doc.add_table(
    rows=1,
    cols=len(df.columns)
)

table.style = 'Table Grid'

# antet
for i, col in enumerate(df.columns):
    table.rows[0].cells[i].text = str(col)

# date
for _, row in df.iterrows():

    cells = table.add_row().cells

    for i, value in enumerate(row):

        if isinstance(value, float):
            cells[i].text = f"{value:.4f}"
        else:
            cells[i].text = str(value)

doc.save(
    "test_detailed_segmentation_features_report.docx"
)

print("Document Word creat cu succes!")