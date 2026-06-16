import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='Temperature Time Series Analysis',
    page_icon=':thermometer:',
    layout='wide',
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    path = Path(__file__).parent / 'data' / 'AverageDailyTemperature.csv'
    df = pd.read_csv(path)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE').reset_index(drop=True)
    # interpolate the handful of missing temp values
    df[['MinTemp', 'MaxTemp', 'AvgTemp']] = (
        df[['MinTemp', 'MaxTemp', 'AvgTemp']].interpolate(method='linear')
    )
    df = df.set_index('DATE')
    return df

df = load_data()

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------

st.sidebar.title('Controls')

temp_col = st.sidebar.selectbox(
    'Temperature metric',
    ['AvgTemp', 'MinTemp', 'MaxTemp'],
    index=0,
)

col_labels = {'AvgTemp': 'Average Temp (°F)', 'MinTemp': 'Min Temp (°F)', 'MaxTemp': 'Max Temp (°F)'}
col_label = col_labels[temp_col]

date_min = df.index.min().date()
date_max = df.index.max().date()

date_range = st.sidebar.date_input(
    'Date range',
    value=(date_min, date_max),
    min_value=date_min,
    max_value=date_max,
)

if len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = date_min, date_max

series = df.loc[str(start_date):str(end_date), temp_col]

rolling_window = st.sidebar.slider('Rolling average window (days)', 7, 90, 30)

forecast_horizon = st.sidebar.slider('Forecast horizon (days)', 30, 365, 90)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title(':thermometer: Temperature Time Series Analysis & Forecasting')
st.markdown(
    f"Daily temperature data • **{series.index.min().strftime('%b %d, %Y')}** "
    f"to **{series.index.max().strftime('%b %d, %Y')}** • "
    f"**{len(series):,}** observations"
)

# ---------------------------------------------------------------------------
# Section 1 – Raw time series + rolling statistics
# ---------------------------------------------------------------------------

st.header('1. Time Series Overview', divider='blue')

col1, col2, col3, col4 = st.columns(4)
col1.metric('Mean (°F)', f"{series.mean():.1f}")
col2.metric('Std Dev (°F)', f"{series.std():.1f}")
col3.metric('Min (°F)', f"{series.min():.0f}")
col4.metric('Max (°F)', f"{series.max():.0f}")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(series.index, series.values, color='steelblue', alpha=0.5, linewidth=0.8, label='Daily')
rolling_mean = series.rolling(rolling_window).mean()
rolling_std = series.rolling(rolling_window).std()
ax.plot(rolling_mean.index, rolling_mean.values, color='orange', linewidth=2,
        label=f'{rolling_window}-day Rolling Mean')
ax.fill_between(series.index,
                rolling_mean - rolling_std,
                rolling_mean + rolling_std,
                alpha=0.2, color='orange', label='±1 Std Dev')
ax.set_ylabel(col_label)
ax.set_title(f'{col_label} with Rolling Statistics')
ax.legend(loc='upper right')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
plt.xticks(rotation=30)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# ---------------------------------------------------------------------------
# Section 2 – Monthly aggregation
# ---------------------------------------------------------------------------

st.header('2. Monthly & Seasonal Patterns', divider='blue')

monthly = series.resample('ME').mean()
month_avg = series.groupby(series.index.month).mean()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

c1, c2 = st.columns(2)

with c1:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(range(1, 13), month_avg.values, color='steelblue', edgecolor='white')
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names, fontsize=8)
    ax.set_ylabel(col_label)
    ax.set_title('Average Temperature by Month')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with c2:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for year in sorted(series.index.year.unique()):
        yr_data = series[series.index.year == year]
        yr_monthly = yr_data.resample('ME').mean()
        ax.plot(yr_monthly.index.month, yr_monthly.values,
                marker='o', markersize=3, linewidth=1.2, label=str(year))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names, fontsize=8)
    ax.set_ylabel(col_label)
    ax.set_title('Year-over-Year Monthly Profile')
    ax.legend(fontsize=8, loc='upper right')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# Box plot by month
fig, ax = plt.subplots(figsize=(12, 4))
data_by_month = [series[series.index.month == m].values for m in range(1, 13)]
bp = ax.boxplot(data_by_month, labels=month_names, patch_artist=True,
                medianprops=dict(color='red', linewidth=2))
for patch in bp['boxes']:
    patch.set_facecolor('lightsteelblue')
ax.set_ylabel(col_label)
ax.set_title('Temperature Distribution by Month')
plt.tight_layout()
st.pyplot(fig)
plt.close()

# ---------------------------------------------------------------------------
# Section 3 – Seasonal Decomposition
# ---------------------------------------------------------------------------

st.header('3. Seasonal Decomposition', divider='blue')

st.markdown(
    "Decomposing the series into **Trend**, **Seasonal**, and **Residual** components "
    "using an additive model with a 365-day period."
)

try:
    decomp_series = series.resample('W').mean().interpolate()
    result = seasonal_decompose(decomp_series, model='additive', period=52)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(decomp_series.index, decomp_series.values, color='steelblue', linewidth=0.8)
    axes[0].set_ylabel('Observed')
    axes[1].plot(result.trend.index, result.trend.values, color='orange', linewidth=1.5)
    axes[1].set_ylabel('Trend')
    axes[2].plot(result.seasonal.index, result.seasonal.values, color='green', linewidth=0.8)
    axes[2].set_ylabel('Seasonal')
    axes[3].plot(result.resid.index, result.resid.values, color='red', linewidth=0.8)
    axes[3].set_ylabel('Residual')
    axes[3].axhline(0, color='black', linestyle='--', linewidth=0.8)
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30)
    fig.suptitle('Additive Seasonal Decomposition (Weekly Aggregation)', fontsize=13, y=1.01)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
except Exception as e:
    st.warning(f"Decomposition unavailable: {e}")

# ---------------------------------------------------------------------------
# Section 4 – Stationarity Test
# ---------------------------------------------------------------------------

st.header('4. Stationarity Test (ADF)', divider='blue')

st.markdown(
    "The **Augmented Dickey-Fuller (ADF)** test checks whether the series has a unit root "
    "(i.e., is non-stationary). A p-value < 0.05 implies stationarity."
)

def run_adf(s, label):
    result = adfuller(s.dropna(), autolag='AIC')
    return {
        'Series': label,
        'ADF Statistic': round(result[0], 4),
        'p-value': round(result[1], 6),
        'Lags Used': result[2],
        'Num Observations': result[3],
        'Stationary (p<0.05)': 'Yes' if result[1] < 0.05 else 'No',
    }

adf_results = pd.DataFrame([
    run_adf(series, f'{temp_col} (original)'),
    run_adf(series.diff().dropna(), f'{temp_col} (first diff)'),
])
st.dataframe(adf_results, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Section 5 – Forecasting
# ---------------------------------------------------------------------------

st.header('5. Forecasting', divider='blue')

st.markdown(
    f"Using the last **{min(365*2, len(series))} days** of data as the training window. "
    f"Forecast horizon: **{forecast_horizon} days**."
)

train_size = max(365, len(series) - forecast_horizon)
train = series.iloc[:train_size]
test = series.iloc[train_size:train_size + forecast_horizon] if len(series) > train_size else pd.Series(dtype=float)

tab1, tab2 = st.tabs(['Holt-Winters Exponential Smoothing', 'ARIMA'])

# --- Holt-Winters ---
with tab1:
    st.subheader('Holt-Winters Exponential Smoothing')
    st.markdown(
        "Holt-Winters with **additive trend** and **additive seasonality** (period = 365) "
        "captures both the long-run trend and annual cycle."
    )
    try:
        hw_model = ExponentialSmoothing(
            train,
            trend='add',
            seasonal='add',
            seasonal_periods=365,
            initialization_method='estimated',
        ).fit(optimized=True)

        future_index = pd.date_range(
            start=train.index[-1] + pd.Timedelta(days=1),
            periods=forecast_horizon,
            freq='D',
        )
        hw_forecast = hw_model.forecast(forecast_horizon)
        hw_forecast.index = future_index

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(train.index[-365:], train.values[-365:], color='steelblue', linewidth=0.9, label='Training (last year)')
        if not test.empty:
            ax.plot(test.index, test.values, color='gray', linewidth=1, label='Actual (test)')
        ax.plot(hw_forecast.index, hw_forecast.values, color='red', linewidth=1.8,
                linestyle='--', label='HW Forecast')
        ax.set_ylabel(col_label)
        ax.set_title('Holt-Winters Forecast')
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        if not test.empty and len(test) >= 7:
            mae = mean_absolute_error(test.values[:len(hw_forecast)], hw_forecast.values[:len(test)])
            rmse = np.sqrt(mean_squared_error(test.values[:len(hw_forecast)], hw_forecast.values[:len(test)]))
            col_a, col_b = st.columns(2)
            col_a.metric('MAE (°F)', f'{mae:.2f}')
            col_b.metric('RMSE (°F)', f'{rmse:.2f}')
    except Exception as e:
        st.warning(f"Holt-Winters failed: {e}")

# --- ARIMA ---
with tab2:
    st.subheader('ARIMA Model')
    st.markdown(
        "ARIMA(p, d, q) on the weekly-averaged series. "
        "Select the order parameters in the sidebar or keep the defaults."
    )
    p = st.slider('AR order (p)', 0, 5, 2, key='arima_p')
    d = st.slider('Integration order (d)', 0, 2, 1, key='arima_d')
    q = st.slider('MA order (q)', 0, 5, 2, key='arima_q')

    arima_series = series.resample('W').mean().interpolate()
    arima_weeks = forecast_horizon // 7 + 1
    arima_train_size = len(arima_series) - arima_weeks
    arima_train = arima_series.iloc[:max(arima_train_size, 52)]
    arima_test = arima_series.iloc[max(arima_train_size, 52):]

    try:
        arima_model = ARIMA(arima_train, order=(p, d, q)).fit()
        arima_forecast = arima_model.forecast(steps=arima_weeks)
        arima_future_idx = pd.date_range(
            start=arima_train.index[-1] + pd.Timedelta(weeks=1),
            periods=arima_weeks,
            freq='W',
        )
        arima_forecast.index = arima_future_idx

        conf_int = arima_model.get_forecast(steps=arima_weeks).conf_int()
        conf_int.index = arima_future_idx

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(arima_train.index[-52:], arima_train.values[-52:], color='steelblue',
                linewidth=0.9, label='Training (last year)')
        if not arima_test.empty:
            ax.plot(arima_test.index, arima_test.values, color='gray', linewidth=1, label='Actual (test)')
        ax.plot(arima_forecast.index, arima_forecast.values, color='red', linewidth=1.8,
                linestyle='--', label='ARIMA Forecast')
        ax.fill_between(arima_future_idx,
                        conf_int.iloc[:, 0], conf_int.iloc[:, 1],
                        color='red', alpha=0.15, label='95% CI')
        ax.set_ylabel(col_label)
        ax.set_title(f'ARIMA({p},{d},{q}) Weekly Forecast')
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.xticks(rotation=30)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.text(arima_model.summary().as_text())

        if not arima_test.empty:
            n = min(len(arima_test), len(arima_forecast))
            mae = mean_absolute_error(arima_test.values[:n], arima_forecast.values[:n])
            rmse = np.sqrt(mean_squared_error(arima_test.values[:n], arima_forecast.values[:n]))
            col_a, col_b = st.columns(2)
            col_a.metric('MAE (°F)', f'{mae:.2f}')
            col_b.metric('RMSE (°F)', f'{rmse:.2f}')
    except Exception as e:
        st.warning(f"ARIMA failed: {e}")

# ---------------------------------------------------------------------------
# Section 6 – Raw data table
# ---------------------------------------------------------------------------

st.header('6. Raw Data', divider='blue')
st.dataframe(df.loc[str(start_date):str(end_date)].reset_index().rename(columns={'DATE': 'Date'}),
             use_container_width=True, hide_index=True)
