import requests
import pandas as pd
import zipfile
import io


def download_latest_gdelt_gkg():
    """
    Download the latest GDELT 2.0 GKG file and extract headlines.
    Output: gdelt_latest_headlines.csv
    """
    lastupdate_url = "http://data.gdeltproject.org/gdeltv2/lastupdate.txt"
    print("Fetching lastupdate.txt ...")
    txt = requests.get(lastupdate_url).text.strip().split("\n")

    # Find the line that contains the GKG file (ends with .gkg.csv.zip)
    gkg_url = None
    for line in txt:
        parts = line.strip().split()
        if len(parts) == 3:
            _, _, url = parts
        else:
            # If format slightly different, take last token as URL
            url = parts[-1]

        if url.endswith(".gkg.csv.zip"):
            gkg_url = url
            break

    if not gkg_url:
        raise RuntimeError("Could not find any .gkg.csv.zip entry in lastupdate.txt")

    print("Latest GKG URL:", gkg_url)

    # Download the GKG ZIP file
    print("Downloading GDELT GKG zip...")
    r = requests.get(gkg_url)
    r.raise_for_status()

    z = zipfile.ZipFile(io.BytesIO(r.content))

    # Usually there is only one CSV inside the zip
    csv_name = z.namelist()[0]
    print("Reading CSV inside zip:", csv_name)

    # GKG is tab-separated, no header, many columns
    df = pd.read_csv(
        z.open(csv_name),
        sep="\t",
        header=None,
        dtype=str,
        low_memory=False
    )

    # Column index 1 = date, 7 = V1Headline (GKG schema)
    df = df[[1, 7]]
    df.columns = ["datetime", "headline"]

    # Drop empty headlines
    df = df.dropna(subset=["headline"])

    out_name = "gdelt_latest_headlines.csv"
    df.to_csv(out_name, index=False, encoding="utf-8")

    print(f"Saved {len(df)} headlines to {out_name}")


if __name__ == "__main__":
    download_latest_gdelt_gkg()
