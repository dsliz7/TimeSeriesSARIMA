import yfinance as yf
from pathlib import Path

# Locate root
utils_dir = Path(__file__).resolve().parent
project_root = utils_dir.parent

# Find/create data folder
data_dir = project_root / "data"
data_dir.mkdir(exist_ok=True)  # parents=True is safe for nested structures

# Download NG=F ticker (Natural Gas Futures)
df = yf.download("NG=F", start="2015-01-01", end="2024-12-31", interval="1mo")

# Rename columns
df = df.reset_index()[["Date", "Close"]]
df.columns = ["date", "price"]

# Save to CSV
path = data_dir / "NGF.CSV"
df.to_csv(path, index=False)

print("Ticker data pulled")
print(df.head())