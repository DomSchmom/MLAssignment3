import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from stationarity_tests import decide_stationarity
from rnn_models import ElmanRNN, JordanRNN, MultiRecurrentRNN, TrainConfig, fit_model

# --- Configuration ---
RUN_CV = True  # Set to False to skip cross-validation and only run final evaluation
RUN_FINAL_EVALUATION = False  # Set to False to skip final model evaluation on the test set

EPOCH_CONFIG = {
    "Berlin Weather": {"ElmanRNN": 60, "JordanRNN": 60, "MultiRecurrentRNN": 60},
    "EUR/USD Log-Returns": {"ElmanRNN": 70, "JordanRNN": 70, "MultiRecurrentRNN": 70},
    "Household Power": {"ElmanRNN": 200, "JordanRNN": 150, "MultiRecurrentRNN": 80},
    "Lynx (log)": {"ElmanRNN": 150, "JordanRNN": 300, "MultiRecurrentRNN": 150},
    "S&P 500 Log-Returns": {"ElmanRNN": 200, "JordanRNN": 100, "MultiRecurrentRNN": 200},
}

berlin_weather_df = None
eurusd_df = None
household_power_df = None
lynx_df = None
sp500_df = None

def load_berlin_weather():
    df = pd.read_csv('/Users/dominik/PycharmProjects/MLAssignment3/data/berlin_weather_daily_2000_2020.csv', parse_dates=['date'])
    df = df.set_index('date')
    return df

def load_eurusd():
    df = pd.read_csv('/Users/dominik/PycharmProjects/MLAssignment3/data/eurusd_daily.csv', parse_dates=['Date'])
    df = df.set_index('Date')
    return df

def load_household_power():
    df = pd.read_csv('/Users/dominik/PycharmProjects/MLAssignment3/data/household_power_hourly.csv', parse_dates=['date'])
    df = df.set_index('date')
    return df

def load_lynx():
    df = pd.read_csv('/Users/dominik/PycharmProjects/MLAssignment3/data/lynx.csv')
    df['time'] = pd.to_datetime(df['time'], format='%Y')
    df = df.set_index('time')
    return df

def load_sp500():
    df = pd.read_csv('/Users/dominik/PycharmProjects/MLAssignment3/data/sp500_daily.csv', parse_dates=['Date'])
    df = df.set_index('Date')
    return df

def load_all_datasets():
    global berlin_weather_df, eurusd_df, household_power_df, lynx_df, sp500_df
    berlin_weather_df = load_berlin_weather()
    eurusd_df = load_eurusd()
    household_power_df = load_household_power()
    lynx_df = load_lynx()
    sp500_df = load_sp500()

def run_stationary_test():
    datasets_to_test = {
        "Berlin Weather (tavg)": (berlin_weather_df, 'tavg'),
        "EUR/USD (Close)": (eurusd_df, 'Close'),
        "Household Power (Global_active_power)": (household_power_df, 'Global_active_power'),
        "Lynx": (lynx_df, 'value'),
        "S&P 500 (Close)": (sp500_df, 'Close'),
    }

    for name, (df, column_name) in datasets_to_test.items():
        if df is not None and column_name in df.columns:
            series = df[column_name].dropna()
            decide_stationarity(series, name=name)
        else:
            print(f"Could not run test for {name}: DataFrame not loaded or column not found.")

load_all_datasets()
run_stationary_test()

# Data preprocessing

print("\n--- Applying Time Index Hygiene Fixes ---")

print("Resampling EUR/USD and S&P 500 to business day frequency ('B')...")
eurusd_df = eurusd_df.resample('B').asfreq()
sp500_df = sp500_df.resample('B').asfreq()

berlin_weather_df = berlin_weather_df.drop(columns=['wdir'])

eurusd_df = eurusd_df.drop(columns=['Volume'])

# --- Feature Engineering ---
print("\n--- Feature Engineering ---")

# --- Berlin Weather: Add calendar features ---
weather_df = berlin_weather_df.copy()
weather_df['month'] = weather_df.index.month
weather_df['day_of_year'] = weather_df.index.dayofyear
weather_df['month_sin'] = np.sin(2 * np.pi * weather_df['month'] / 12)
weather_df['month_cos'] = np.cos(2 * np.pi * weather_df['month'] / 12)
weather_df['day_sin'] = np.sin(2 * np.pi * weather_df['day_of_year'] / 365)
weather_df['day_cos'] = np.cos(2 * np.pi * weather_df['day_of_year'] / 365)
weather_df = weather_df.drop(columns=['month', 'day_of_year'])
print("Added calendar features to Berlin Weather data.")

# --- Household Power: Add more features ---
power_df = household_power_df.copy()
power_df['hour'] = power_df.index.hour
power_df['day_of_week'] = power_df.index.dayofweek
power_df['hour_sin'] = np.sin(2 * np.pi * power_df['hour'] / 24)
power_df['hour_cos'] = np.cos(2 * np.pi * power_df['hour'] / 24)
power_df['weekday_sin'] = np.sin(2 * np.pi * power_df['day_of_week'] / 7)
power_df['weekday_cos'] = np.cos(2 * np.pi * power_df['day_of_week'] / 7)
power_df['is_weekend'] = power_df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
power_df = power_df.drop(columns=['hour', 'day_of_week'])
print("Added calendar and other features to Household Power data.")

def add_financial_features(df, name):
    df_feat = df.copy()
    log_returns = np.log(df_feat['Close']).diff()
    df_feat['rolling_vol_20d'] = log_returns.rolling(window=20).std()
    if 'S&P 500' in name:
        df_feat['mean_return_5d'] = log_returns.rolling(window=5).mean()
    df_feat.dropna(inplace=True)
    print(f"Added rolling volatility/mean features to {name} data.")
    return df_feat

eurusd_df_feat = add_financial_features(eurusd_df, "EUR/USD")
sp500_df_feat = add_financial_features(sp500_df, "S&P 500")


print("Missing values before handling:")
print("\nBerlin Weather:")
print(weather_df.isnull().sum())
print("\nEUR/USD:")
print(eurusd_df.isnull().sum())
print("\nHousehold Power:")
print(household_power_df.isnull().sum())
print("\nLynx:")
print(lynx_df.isnull().sum())
print("\nS&P 500:")
print(sp500_df.isnull().sum())

# --- Handling missing values ---

print("\nHandling missing values using forward fill (ffill)...")

berlin_weather_df.ffill(inplace=True)
weather_df.ffill(inplace=True)
eurusd_df.ffill(inplace=True)
eurusd_df_feat.ffill(inplace=True)
household_power_df.ffill(inplace=True)
lynx_df.ffill(inplace=True)
sp500_df.ffill(inplace=True)
sp500_df_feat.ffill(inplace=True)

print("\nMissing values after handling:")
print("\nBerlin Weather:")
print(berlin_weather_df.isnull().sum())
print("\nEUR/USD:")
print(eurusd_df.isnull().sum())
print("\nHousehold Power:")
print(household_power_df.isnull().sum())
print("\nLynx:")
print(lynx_df.isnull().sum())
print("\nS&P 500:")
print(sp500_df.isnull().sum())

def check_time_index_hygiene(df, name):

    print(f"\n--- Checking Time Index Hygiene for {name} ---")

    if not isinstance(df.index, pd.DatetimeIndex):
        print(f"Warning: Index is not a DatetimeIndex (it's {type(df.index)}). Time series functionalities may be limited.")
        return

    if df.index.is_monotonic_increasing:
        print("Index is monotonic increasing: OK")
    else:
        print("Warning: Index is not monotonic increasing. Consider sorting the index.")

    if df.index.has_duplicates:
        print(f"Warning: Index has duplicate timestamps. Found {df.index.duplicated().sum()} duplicates.")
    else:
        print("Index has no duplicate timestamps: OK")

    inferred_freq = pd.infer_freq(df.index)
    if inferred_freq:
        print(f"Inferred frequency: {inferred_freq}. The time series is regular.")

        full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq=inferred_freq)
        missing_dates = full_range.difference(df.index)
        if not missing_dates.empty:
            print(f"Warning: There are {len(missing_dates)} missing timestamps for the inferred frequency '{inferred_freq}'.")
        else:
            print("Index is complete for the inferred frequency: OK")

    else:
        print("Warning: Could not infer a regular frequency. The time series is irregular.")

check_time_index_hygiene(berlin_weather_df, "Berlin Weather")
check_time_index_hygiene(eurusd_df, "EUR/USD")
check_time_index_hygiene(household_power_df, "Household Power")
check_time_index_hygiene(lynx_df, "Lynx")
check_time_index_hygiene(sp500_df, "S&P 500")

def split_dataframe(df, name):
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * (0.7 + 0.15))

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    print(f"{name}: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_df, val_df, test_df

power_train_df, power_val_df, power_test_df = split_dataframe(power_df, "Household Power")
weather_train_df, weather_val_df, weather_test_df = split_dataframe(weather_df, "Berlin Weather")
eurusd_train_df, eurusd_val_df, eurusd_test_df = split_dataframe(eurusd_df_feat, "EUR/USD")
sp500_train_df, sp500_val_df, sp500_test_df = split_dataframe(sp500_df_feat, "S&P 500")
lynx_train_df, lynx_val_df, lynx_test_df = split_dataframe(lynx_df, "Lynx")


def create_all_windows_for_dataset(train_df, val_df, test_df, target_column, feature_columns, L, H, s, name, transformation=None, scale=True):

    train_df_proc = train_df.copy()
    val_df_proc = val_df.copy()
    test_df_proc = test_df.copy()

    if transformation == 'log':
        train_df_proc[target_column] = np.log(train_df_proc[target_column] + 1e-8)
        val_df_proc[target_column] = np.log(val_df_proc[target_column] + 1e-8)
        test_df_proc[target_column] = np.log(test_df_proc[target_column] + 1e-8)
    elif transformation == 'log_returns':
        train_df_proc[target_column] = np.log(train_df_proc[target_column]).diff()
        val_df_proc[target_column] = np.log(val_df_proc[target_column]).diff()
        test_df_proc[target_column] = np.log(test_df_proc[target_column]).diff()
        # Drop NaNs created by diff()
        train_df_proc.dropna(inplace=True)
        val_df_proc.dropna(inplace=True)
        test_df_proc.dropna(inplace=True)


    scaler_features = None
    scaler_target = None
    if scale:
        scaler_features = StandardScaler()
        scaler_target = StandardScaler()

        train_df_proc[feature_columns] = scaler_features.fit_transform(train_df_proc[feature_columns])
        train_df_proc[target_column] = scaler_target.fit_transform(train_df_proc[[target_column]]).flatten()

        val_df_proc[feature_columns] = scaler_features.transform(val_df_proc[feature_columns])
        val_df_proc[target_column] = scaler_target.transform(val_df_proc[[target_column]]).flatten()
        test_df_proc[feature_columns] = scaler_features.transform(test_df_proc[feature_columns])
        test_df_proc[target_column] = scaler_target.transform(test_df_proc[[target_column]]).flatten()

    X_train, y_train = create_sliding_windows_multi_feature(train_df_proc, feature_columns, target_column, L, H, s)
    X_val, y_val = create_sliding_windows_multi_feature(val_df_proc, feature_columns, target_column, L, H, s)
    X_test, y_test = create_sliding_windows_multi_feature(test_df_proc, feature_columns, target_column, L, H, s)


    print(f"{name}: Train X/y {X_train.shape}/{y_train.shape}, Val X/y {X_val.shape}/{y_val.shape}, Test X/y {X_test.shape}/{y_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test, (scaler_features, scaler_target)


def create_sliding_windows_multi_feature(df, feature_cols, target_col, L, H, s):

    X, y = [], []
    feature_values = df[feature_cols].values
    target_values = df[target_col].values

    for i in range(0, len(df) - L - H + 1, s):
        X.append(feature_values[i:(i + L), :])
        y.append(target_values[(i + L):(i + L + H)])
    return np.array(X), np.array(y)


def create_sliding_windows(series, L, H, s):

    X, y = [], []
    series_values = series.values
    for i in range(0, len(series_values) - L - H + 1, s):
        X.append(series_values[i:(i + L)])
        y.append(series_values[(i + L):(i + L + H)])
    return np.array(X), np.array(y)


print("\n--- Creating Sliding Windows for Forecasting ---")

power_feature_cols = [
    'Global_active_power', 'Voltage',
    'hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'is_weekend'
]
power_target_col = 'Global_active_power'
X_power_train, y_power_train, X_power_val, y_power_val, X_power_test, y_power_test, scaler_power = \
    create_all_windows_for_dataset(power_train_df, power_val_df, power_test_df,
                                 target_column=power_target_col,
                                 feature_columns=power_feature_cols,
                                 L=168, H=24, s=24, name="Household Power")

weather_feature_cols = [
    'tavg', 'tmin', 'tmax', 'prcp', 'wspd', 'wpgt', 'pres', 'tsun',
    'month_sin', 'month_cos', 'day_sin', 'day_cos'
]
X_weather_train, y_weather_train, X_weather_val, y_weather_val, X_weather_test, y_weather_test, scaler_weather = \
    create_all_windows_for_dataset(weather_train_df, weather_val_df, weather_test_df,
                                 target_column='tavg', feature_columns=weather_feature_cols,
                                 L=60, H=7, s=7, name="Berlin Weather")

eurusd_feature_cols = ['Close', 'rolling_vol_20d']
X_eurusd_train, y_eurusd_train, X_eurusd_val, y_eurusd_val, X_eurusd_test, y_eurusd_test, scaler_eurusd = \
    create_all_windows_for_dataset(eurusd_train_df, eurusd_val_df, eurusd_test_df,
                                 target_column='Close', feature_columns=eurusd_feature_cols,
                                 L=30, H=2, s=1, name="EUR/USD Log-Returns", transformation='log_returns')

sp500_feature_cols = ['Close', 'rolling_vol_20d', 'mean_return_5d']
X_sp500_train, y_sp500_train, X_sp500_val, y_sp500_val, X_sp500_test, y_sp500_test, scaler_sp500 = \
    create_all_windows_for_dataset(sp500_train_df, sp500_val_df, sp500_test_df,
                                 target_column='Close', feature_columns=sp500_feature_cols,
                                 L=30, H=2, s=1, name="S&P 500 Log-Returns", transformation='log_returns')

X_lynx_train, y_lynx_train, X_lynx_val, y_lynx_val, X_lynx_test, y_lynx_test, scaler_lynx = \
    create_all_windows_for_dataset(lynx_train_df, lynx_val_df, lynx_test_df,
                                 target_column='value', feature_columns=['value'],
                                 L=16, H=1, s=1, name="Lynx (log)", transformation='log')


# --- Cross-Validation ---
def plot_comparison_curves(histories, dataset_name):
    folder = "learning_curves"
    if not os.path.exists(folder):
        os.makedirs(folder)

    plt.figure(figsize=(12, 8))
    colors = {'ElmanRNN': 'blue', 'JordanRNN': 'green', 'MultiRecurrentRNN': 'red'}

    for model_name, (train_hist, val_hist) in histories.items():
        color = colors.get(model_name, 'black') # Fallback to black if model name not in dict
        plt.plot(train_hist, label=f"{model_name} Train Loss", color=color, linestyle='-')
        plt.plot(val_hist, label=f"{model_name} Val Loss", color=color, linestyle='--')

    plt.title(f"Learning Curve Comparison on {dataset_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(True)
    # Sanitize filename
    filename = f"comparison_{dataset_name}.png".replace(" ", "_").replace("/", "")
    plt.savefig(os.path.join(folder, filename))
    plt.close()


def plot_test_predictions(y_true, y_pred, model_name, dataset_name, H_out):
    folder = "test_predictions"
    if not os.path.exists(folder):
        os.makedirs(folder)

    plt.figure(figsize=(15, 8))
    plt.plot(y_true.flatten(), label='Actual Values', color='gray')

    for h in range(H_out):

        num_preds = y_pred.shape[0]
        indices = np.arange(num_preds) + h
        plt.plot(indices, y_pred[:, h], label=f'Predicted (H={h+1})', linestyle='--')

    plt.title(f'Test Set Predictions for {dataset_name} using {model_name}')
    plt.xlabel('Time Step in Test Set')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    filename = f"test_{dataset_name}_{model_name}.png".replace(" ", "_").replace("/", "")
    plt.savefig(os.path.join(folder, filename))
    plt.close()


def run_cross_validation(model_class, X_train, y_train, X_val, y_val, H_out, name, train_cfg, n_splits=5):

    model_name = model_class.__name__
    print(f"\n--- Running CV for {name} with {model_name} ---")

    X_cv = np.concatenate((X_train, X_val), axis=0)
    y_cv = np.concatenate((y_train, y_val), axis=0)

    if X_cv.ndim == 2:
        X_cv = np.expand_dims(X_cv, axis=2)

    D = X_cv.shape[2]
    H_hidden = 32
    if name == "Household Power" and model_class in [JordanRNN, MultiRecurrentRNN]:
        H_hidden = 16
    elif name in ["EUR/USD Log-Returns", "S&P 500 Log-Returns", "Lynx (log)"]:
        H_hidden = 8

    tscv = TimeSeriesSplit(n_splits=n_splits)
    val_losses = []
    all_train_hists, all_val_hists = [], []

    for i, (train_index, val_index) in enumerate(tscv.split(X_cv)):
        print(f"  Fold {i+1}/{n_splits}...")
        X_tr, X_va = X_cv[train_index], X_cv[val_index]
        y_tr, y_va = y_cv[train_index], y_cv[val_index]

        dropout_rate = train_cfg.dropout
        if model_class == ElmanRNN:
            model = model_class(D=D, H_hidden=H_hidden, H_out=H_out, dropout=dropout_rate)
            target_col_for_y0 = None
        else:
            model = model_class(D=D, H_hidden=H_hidden, dropout=dropout_rate)
            target_col_for_y0 = 0 #TODO: check this

        _, val_loss, train_hist, val_hist = fit_model(model, X_tr, y_tr, X_va, y_va, H_out,
                                target_col_for_y0=target_col_for_y0, cfg=train_cfg)
        val_losses.append(val_loss)
        all_train_hists.append(train_hist)
        all_val_hists.append(val_hist)

    mean_loss = np.mean(val_losses)
    std_loss = np.std(val_losses)

    avg_train_hist = np.mean(all_train_hists, axis=0)
    avg_val_hist = np.mean(all_val_hists, axis=0)

    print(f"CV Results for {name} ({model_name}): Mean Val Loss: {mean_loss:.4f} (+/- {std_loss:.4f})")
    return mean_loss, std_loss, (avg_train_hist, avg_val_hist)

base_train_cfg = TrainConfig(epochs=300, lr=1e-3, loss='mse', weight_decay=0.0, dropout=0.0)

power_train_cfg = TrainConfig(epochs=300, lr=1e-3, loss='huber', weight_decay=5e-4, dropout=0.25)
eurusd_train_cfg = TrainConfig(epochs=300, lr=1e-3, loss='huber', weight_decay=0.0, dropout=0.0)
sp500_train_cfg = TrainConfig(epochs=300, lr=1e-3, loss='huber', weight_decay=0.0, dropout=0.0)
lynx_train_cfg = TrainConfig(epochs=300, lr=1e-3, loss='huber', weight_decay=1e-3, dropout=0.15)


datasets_for_cv = [
    {
        "name": "Household Power", "H_out": 24,
        "data": (X_power_train, y_power_train, X_power_val, y_power_val),
        "cfg": power_train_cfg
    },
    {
        "name": "Berlin Weather", "H_out": 7,
        "data": (X_weather_train, y_weather_train, X_weather_val, y_weather_val),
        "cfg": base_train_cfg
    },
    {
        "name": "EUR/USD Log-Returns", "H_out": 2,
        "data": (X_eurusd_train, y_eurusd_train, X_eurusd_val, y_eurusd_val),
        "cfg": eurusd_train_cfg
    },
    {
        "name": "S&P 500 Log-Returns", "H_out": 2,
        "data": (X_sp500_train, y_sp500_train, X_sp500_val, y_sp500_val),
        "cfg": sp500_train_cfg
    },
    {
        "name": "Lynx (log)", "H_out": 1,
        "data": (X_lynx_train, y_lynx_train, X_lynx_val, y_lynx_val),
        "cfg": lynx_train_cfg
    }
]

models_to_run = [ElmanRNN, JordanRNN, MultiRecurrentRNN]
results = {}

if RUN_CV:
    for dataset_config in datasets_for_cv:
        name = dataset_config["name"]
        H_out = dataset_config["H_out"]
        X_tr, y_tr, X_va, y_va = dataset_config["data"]
        train_cfg = dataset_config["cfg"]

        results[name] = {}
        histories_for_plot = {}

        for model_class in models_to_run:
            model_name = model_class.__name__

            cv_epochs = dataset_config["cfg"].epochs
            current_train_cfg = TrainConfig(
                epochs=cv_epochs,
                lr=train_cfg.lr,
                loss=train_cfg.loss,
                weight_decay=train_cfg.weight_decay,
                dropout=train_cfg.dropout
            )

            mean_loss, std_loss, history = run_cross_validation(model_class, X_tr, y_tr, X_va, y_va, H_out, name, current_train_cfg)
            results[name][model_name] = (mean_loss, std_loss)
            histories_for_plot[model_name] = history

        print(f"\n--- Generating comparison plot for {name} ---")
        plot_comparison_curves(histories_for_plot, name)


    print("\n\n--- Cross-Validation Results Summary ---")
    for name, model_results in results.items():
        print(f"\nDataset: {name}")
        for model_name, (mean_loss, std_loss) in model_results.items():
            print(f"  - {model_name:<20}: Mean Val Loss = {mean_loss:.4f} (+/- {std_loss:.4f})")

if RUN_FINAL_EVALUATION:
    print("\n\n--- Final Model Evaluation on Test Set ---")

    test_results = {}
    dataset_map = {
        "Household Power": (X_power_train, y_power_train, X_power_val, y_power_val, X_power_test, y_power_test, 24, power_train_cfg),
        "Berlin Weather": (X_weather_train, y_weather_train, X_weather_val, y_weather_val, X_weather_test, y_weather_test, 7, base_train_cfg),
        "EUR/USD Log-Returns": (X_eurusd_train, y_eurusd_train, X_eurusd_val, y_eurusd_val, X_eurusd_test, y_eurusd_test, 2, eurusd_train_cfg),
        "S&P 500 Log-Returns": (X_sp500_train, y_sp500_train, X_sp500_val, y_sp500_val, X_sp500_test, y_sp500_test, 2, sp500_train_cfg),
        "Lynx (log)": (X_lynx_train, y_lynx_train, X_lynx_val, y_lynx_val, X_lynx_test, y_lynx_test, 1, lynx_train_cfg),
    }
    for name, (X_tr, y_tr, X_va, y_va, X_te, y_te, H_out, base_cfg) in dataset_map.items():
        print(f"\n--- Evaluating Dataset: {name} ---")
        test_results[name] = {}

        X_train_full = np.concatenate((X_tr, X_va), axis=0)
        y_train_full = np.concatenate((y_tr, y_va), axis=0)
        D = X_train_full.shape[2]
        for model_class in models_to_run:
            model_name = model_class.__name__
            print(f"  Training final {model_name} model...")

            # Get final training epochs from config
            final_epochs = EPOCH_CONFIG[name][model_name]
            final_train_cfg = TrainConfig(
                epochs=final_epochs,
                lr=base_cfg.lr,
                loss=base_cfg.loss,
                weight_decay=base_cfg.weight_decay,
                dropout=base_cfg.dropout
            )

            H_hidden = 32
            if name == "Household Power" and model_class in [JordanRNN, MultiRecurrentRNN]: H_hidden = 16
            elif name in ["EUR/USD Log-Returns", "S&P 500 Log-Returns", "Lynx (log)"]: H_hidden = 8

            dropout_rate = final_train_cfg.dropout
            if model_class == ElmanRNN:
                model = model_class(D=D, H_hidden=H_hidden, H_out=H_out, dropout=dropout_rate)
                target_col_for_y0 = None
            else:
                model = model_class(D=D, H_hidden=H_hidden, dropout=dropout_rate)
                target_col_for_y0 = 0
            final_model, test_loss, _, _ = fit_model(
                model, X_train_full, y_train_full, X_te, y_te, H_out,
                target_col_for_y0=target_col_for_y0, cfg=final_train_cfg
            )

            test_results[name][model_name] = test_loss
            print(f"  > Final Test Loss for {model_name}: {test_loss:.4f}")

            from rnn_models import predict
            y_pred_test = predict(final_model, X_te, H_out, target_col_for_y0)
            plot_test_predictions(y_te, y_pred_test, model_name, name, H_out)
            print(f"  > Saved test prediction plot for {model_name}.")
    print("\n\n--- Final Test Set Evaluation Summary ---")
    for name, model_results in test_results.items():
        print(f"\nDataset: {name}")
        for model_name, test_loss in model_results.items():
            print(f"  - {model_name:<20}: Final Test Loss = {test_loss:.4f}")
