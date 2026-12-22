"""Parse the official MedQuAD XML (github.com/abachaa/MedQuAD) into Question / Answer / qtype rows."""
import glob, sys, xml.etree.ElementTree as ET
import pandas as pd

def load(root):
    rows = []
    for path in glob.glob(f"{root}/*/*.xml"):
        try:
            doc = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for qa in doc.iter("QAPair"):
            q, a = qa.find("Question"), qa.find("Answer")
            if q is None or a is None or not (a.text or "").strip():
                continue          # MedlinePlus folders 10-12 ship without answers (copyright)
            rows.append({"qtype": q.get("qtype", ""), "Question": q.text or "", "Answer": a.text})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = load(sys.argv[1]); print(df.shape); print(df.qtype.value_counts().head(8))
