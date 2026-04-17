"""
Smart Agriculture Analytics - Crop Yield Prediction
Using Random Forest Regression
Dataset: 19,689 records | 9 features | 55 crops | 30 states | 1997-2020
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  SMART AGRICULTURE - CROP YIELD PREDICTION MODEL")
print("=" * 60)

df = pd.read_csv("crop_yield.csv")
df.columns = df.columns.str.strip()

# Strip whitespace from string columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

print(f"\n📦 Dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Crops: {df['crop'].nunique()} | States: {df['state'].nunique()} | Years: {df['year'].min()}–{df['year'].max()}")
print(f"   Seasons: {', '.join(df['season'].unique())}")
print(f"   Missing values: {df.isnull().sum().sum()}")

# Remove extreme outliers (top 1%) from yield
q99 = df["yield"].quantile(0.99)
df_clean = df[df["yield"] <= q99].copy()
print(f"\n🧹 After outlier removal (top 1%): {df_clean.shape[0]:,} rows retained")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
le_crop    = LabelEncoder()
le_state   = LabelEncoder()
le_season  = LabelEncoder()

df_clean["crop_enc"]   = le_crop.fit_transform(df_clean["crop"])
df_clean["state_enc"]  = le_state.fit_transform(df_clean["state"])
df_clean["season_enc"] = le_season.fit_transform(df_clean["season"])

# Derived features
df_clean["log_area"]        = np.log1p(df_clean["area"])
df_clean["log_fertilizer"]  = np.log1p(df_clean["fertilizer"])
df_clean["log_pesticide"]   = np.log1p(df_clean["pesticide"])
df_clean["fert_per_area"]   = df_clean["fertilizer"] / (df_clean["area"] + 1)
df_clean["pest_per_area"]   = df_clean["pesticide"]  / (df_clean["area"] + 1)

FEATURES = [
    "crop_enc", "state_enc", "season_enc", "year",
    "log_area", "log_fertilizer", "log_pesticide",
    "fert_per_area", "pest_per_area"
]
TARGET = "yield"

X = df_clean[FEATURES]
y = df_clean[TARGET]

# ─────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\n📊 Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

# ─────────────────────────────────────────────
# 4. RANDOM FOREST MODEL
# ─────────────────────────────────────────────
print("\n🌲 Training Random Forest Regressor ...")

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
print("   Training complete ✓")

# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
y_pred = rf.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

cv_scores = cross_val_score(rf, X, y, cv=5, scoring="r2", n_jobs=-1)

print("\n" + "─" * 40)
print("  MODEL PERFORMANCE")
print("─" * 40)
print(f"  MAE  : {mae:.4f}")
print(f"  RMSE : {rmse:.4f}")
print(f"  R²   : {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  (5-fold)")
print("─" * 40)

# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
feat_imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
FEATURE_LABELS = {
    "crop_enc": "Crop Type",
    "state_enc": "State",
    "season_enc": "Season",
    "year": "Year",
    "log_area": "Area (log)",
    "log_fertilizer": "Fertilizer (log)",
    "log_pesticide": "Pesticide (log)",
    "fert_per_area": "Fertilizer/Area",
    "pest_per_area": "Pesticide/Area"
}
feat_imp.index = [FEATURE_LABELS[f] for f in feat_imp.index]

# ─────────────────────────────────────────────
# 7. TOP CROPS BY AVERAGE YIELD
# ─────────────────────────────────────────────
top_crops = df_clean.groupby("crop")["yield"].mean().nlargest(10)

# ─────────────────────────────────────────────
# 8. VISUALISATION DASHBOARD
# ─────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
COLORS = {
    "primary": "#2E8B57",
    "secondary": "#4682B4",
    "accent": "#FF6B35",
    "light": "#90EE90",
    "bg": "#F8FFF8"
}

fig = plt.figure(figsize=(20, 18), facecolor=COLORS["bg"])
fig.suptitle(
    "🌾 Smart Agriculture Analytics — Crop Yield Prediction (Random Forest)",
    fontsize=18, fontweight="bold", y=0.98, color="#1a3a1a"
)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Panel 1: Actual vs Predicted ──────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
sample_idx = np.random.choice(len(y_test), min(800, len(y_test)), replace=False)
ax1.scatter(
    y_test.iloc[sample_idx], y_pred[sample_idx],
    alpha=0.4, color=COLORS["primary"], edgecolors="none", s=20
)
lim = max(y_test.max(), y_pred.max())
ax1.plot([0, lim], [0, lim], "r--", lw=1.5, label="Perfect prediction")
ax1.set_xlabel("Actual Yield", fontsize=11)
ax1.set_ylabel("Predicted Yield", fontsize=11)
ax1.set_title(f"Actual vs Predicted Yield  (R² = {r2:.3f})", fontsize=13, fontweight="bold")
ax1.legend(fontsize=10)
ax1.set_facecolor(COLORS["bg"])

# ── Panel 2: Metrics Summary ──────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
ax2.axis("off")
ax2.set_facecolor(COLORS["bg"])
metrics_text = (
    f"  MODEL METRICS\n"
    f"{'─'*24}\n"
    f"  R²   Score :  {r2:.4f}\n"
    f"  MAE        :  {mae:.4f}\n"
    f"  RMSE       :  {rmse:.4f}\n\n"
    f"  CV R² (5-fold)\n"
    f"  Mean : {cv_scores.mean():.4f}\n"
    f"  Std  : {cv_scores.std():.4f}\n\n"
    f"  Dataset\n"
    f"  Train : {len(X_train):,} rows\n"
    f"  Test  : {len(X_test):,} rows\n"
    f"  Trees : 200"
)
ax2.text(
    0.05, 0.95, metrics_text,
    transform=ax2.transAxes,
    fontsize=10.5, va="top", ha="left",
    fontfamily="monospace",
    bbox=dict(facecolor="white", edgecolor=COLORS["primary"], boxstyle="round,pad=0.6", linewidth=1.5)
)

# ── Panel 3: Feature Importance ───────────────────────────────
ax3 = fig.add_subplot(gs[1, :2])
colors_fi = [COLORS["primary"] if i < 3 else COLORS["secondary"] for i in range(len(feat_imp))]
bars = ax3.barh(feat_imp.index[::-1], feat_imp.values[::-1], color=colors_fi[::-1], edgecolor="white")
for bar, val in zip(bars, feat_imp.values[::-1]):
    ax3.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
             f"{val:.3f}", va="center", ha="left", fontsize=9, color="#333")
ax3.set_title("Feature Importance (Mean Decrease Impurity)", fontsize=13, fontweight="bold")
ax3.set_xlabel("Importance Score", fontsize=11)
ax3.set_facecolor(COLORS["bg"])

# ── Panel 4: Residuals Distribution ───────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
residuals = y_test.values - y_pred
ax4.hist(residuals, bins=50, color=COLORS["secondary"], edgecolor="white", alpha=0.8)
ax4.axvline(0, color="red", linestyle="--", lw=1.5)
ax4.set_title("Residuals Distribution", fontsize=13, fontweight="bold")
ax4.set_xlabel("Residual (Actual − Predicted)", fontsize=10)
ax4.set_ylabel("Frequency", fontsize=10)
ax4.set_facecolor(COLORS["bg"])

# ── Panel 5: Top 10 Crops by Average Yield ───────────────────
ax5 = fig.add_subplot(gs[2, :2])
cmap_colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_crops)))
ax5.barh(top_crops.index[::-1], top_crops.values[::-1],
         color=cmap_colors[::-1], edgecolor="white")
for i, (name, val) in enumerate(zip(top_crops.index[::-1], top_crops.values[::-1])):
    ax5.text(val + 5, i, f"{val:.1f}", va="center", fontsize=9, color="#333")
ax5.set_title("Top 10 Crops by Average Yield", fontsize=13, fontweight="bold")
ax5.set_xlabel("Average Yield", fontsize=11)
ax5.set_facecolor(COLORS["bg"])

# ── Panel 6: Yield Trend Over Years ───────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
yearly = df_clean.groupby("year")["yield"].mean()
ax6.plot(yearly.index, yearly.values, color=COLORS["accent"], lw=2, marker="o", markersize=4)
ax6.fill_between(yearly.index, yearly.values, alpha=0.15, color=COLORS["accent"])
ax6.set_title("Average Yield Trend (1997–2020)", fontsize=13, fontweight="bold")
ax6.set_xlabel("Year", fontsize=10)
ax6.set_ylabel("Avg Yield", fontsize=10)
ax6.set_facecolor(COLORS["bg"])

plt.savefig("C:\Soil Crop Yield Prediction\crop_yield_plot.png", dpi=150, bbox_inches="tight")
print("\n📊 Dashboard saved → crop_yield_dashboard.png")

# ─────────────────────────────────────────────
# 9. SAMPLE PREDICTION FUNCTION
# ─────────────────────────────────────────────
def predict_yield(crop_name, state_name, season_name, year,
                  area, fertilizer, pesticide):
    """Predict yield for given inputs."""
    crop_e   = le_crop.transform([crop_name])[0]   if crop_name   in le_crop.classes_   else 0
    state_e  = le_state.transform([state_name])[0] if state_name  in le_state.classes_  else 0
    season_e = le_season.transform([season_name])[0] if season_name in le_season.classes_ else 0

    row = pd.DataFrame([{
        "crop_enc": crop_e, "state_enc": state_e, "season_enc": season_e,
        "year": year,
        "log_area": np.log1p(area),
        "log_fertilizer": np.log1p(fertilizer),
        "log_pesticide": np.log1p(pesticide),
        "fert_per_area": fertilizer / (area + 1),
        "pest_per_area": pesticide  / (area + 1)
    }])
    return rf.predict(row)[0]

# Demo predictions
print("\n🔮 SAMPLE PREDICTIONS")
print("─" * 50)
examples = [
    ("Rice",  "West Bengal", "Kharif", 2020, 50000, 15000, 3000),
    ("Wheat", "Punjab",      "Rabi",   2020, 80000, 25000, 5000),
    ("Maize", "Karnataka",   "Kharif", 2019, 20000,  8000, 1500),
]
for crop, state, season, yr, area, fert, pest in examples:
    pred = predict_yield(crop, state, season, yr, area, fert, pest)
    print(f"  {crop:<12} | {state:<14} | {season:<7} | {yr} → Predicted Yield: {pred:.3f}")

print("\n✅ Model pipeline complete!")
print(f"   Final R² on test set: {r2:.4f}")
