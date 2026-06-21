import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import optuna
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from functools import partial

# Set matplotlib to use a font that supports English characters
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']  # Use a common English font
plt.rcParams['axes.unicode_minus'] = False  # Ensure minus signs are displayed correctly

# Ignore all warnings
warnings.filterwarnings("ignore")

# ============ 全局参数设置 ============
TEST_SIZE = 0.3  # 测试集比例
N_TRIALS = 100  # 贝叶斯优化的试验次数（统一设置）
N_JOBS = -1  # 并行计算使用的CPU核心数（-1表示使用所有核心）
RANDOM_STATE = 42

# Define data file paths
data_files = {
    '正弯矩作用下3车道04公路一级': '正弯矩作用下3车道04公路一级混合效应比.xlsx',
    '正弯矩作用下3车道15公路一级': '正弯矩作用下3车道15公路一级混合效应比.xlsx',
    '正弯矩作用下3车道汽超20': '正弯矩作用下3车道汽超20混合效应比.xlsx',
    '负弯矩作用下3车道04公路一级': '负弯矩作用下3车道04公路一级混合效应比.xlsx',
    '负弯矩作用下3车道15公路一级': '负弯矩作用下3车道15公路一级混合效应比.xlsx',
    '负弯矩作用下3车道汽超20': '负弯矩作用下3车道汽超20混合效应比.xlsx',
    '剪力下3车道04公路一级': '剪力下3车道04公路一级混合效应比.xlsx',
    '剪力下3车道15公路一级': '剪力下3车道15公路一级混合效应比.xlsx',
    '剪力下3车道汽超20': '剪力下3车道汽超20混合效应比.xlsx',
}

# Define algorithms and their objective functions
algorithms = {
    'RandomForest': {
        'objective': lambda trial, X_train, y_train: objective_rf(trial, X_train, y_train),
        'model_class': RandomForestRegressor,
    },
    'GradientBoosting': {
        'objective': lambda trial, X_train, y_train: objective_gb(trial, X_train, y_train),
        'model_class': GradientBoostingRegressor,
    },
    'AdaBoost': {
        'objective': lambda trial, X_train, y_train: objective_ada(trial, X_train, y_train),
        'model_class': AdaBoostRegressor,
    },
    'MLP': {
        'objective': lambda trial, X_train, y_train: objective_mlp(trial, X_train, y_train),
        'model_class': MLPRegressor,
    },
    'KNN': {
        'objective': lambda trial, X_train, y_train: objective_knn(trial, X_train, y_train),
        'model_class': KNeighborsRegressor,
    },
    # 'SVR': {
    #     'objective': lambda trial, X_train, y_train: objective_svr(trial, X_train, y_train),
    #     'model_class': SVR,
    # },
    'XGBoost': {
        'objective': lambda trial, X_train, y_train: objective_xgb(trial, X_train, y_train),
        'model_class': xgb.XGBRegressor,
    },
    'LightGBM': {
        'objective': lambda trial, X_train, y_train: objective_lgb(trial, X_train, y_train),
        'model_class': lgb.LGBMRegressor,
    }
    # 'CatBoost': {
    #     'objective': lambda trial, X_train, y_train: objective_cat(trial, X_train, y_train),
    #     'model_class': CatBoostRegressor,
    # }
}


# Define objective functions for each algorithm
def objective_rf(trial, X_train, y_train):
    n_estimators = trial.suggest_int('n_estimators', 10, 800)
    max_depth = trial.suggest_int('max_depth', 1, 100)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 100)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 50)
    max_features = trial.suggest_float('max_features', 0.1, 1.0)

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=RANDOM_STATE,
        n_jobs=1  # 在并行优化中，模型内部不使用并行
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_gb(trial, X_train, y_train):
    max_depth = trial.suggest_int('max_depth', 1, 20, step=1)
    n_estimators = trial.suggest_int('n_estimators', 1, 1000, step=5)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 1, step=0.01)
    subsample = trial.suggest_float('subsample', 0.2, 0.9, step=0.01)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 100)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 50)

    model = GradientBoostingRegressor(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        subsample=subsample,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_ada(trial, X_train, y_train):
    n_estimators = trial.suggest_int('n_estimators', 1, 1000, step=5)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 1, step=0.01)
    base_estimator_max_depth = trial.suggest_int('base_estimator_max_depth', 1, 10)

    base_estimator = DecisionTreeRegressor(
        max_depth=base_estimator_max_depth,
        random_state=RANDOM_STATE
    )

    model = AdaBoostRegressor(
        estimator=base_estimator,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_mlp(trial, X_train, y_train):
    hidden_layer_sizes = trial.suggest_int('hidden_layer_sizes', 10, 200, step=10)
    alpha = trial.suggest_loguniform('alpha', 1e-5, 1e-1)
    batch_size = trial.suggest_categorical('batch_size', [10, 20, 50, 100])
    max_iter = trial.suggest_int('max_iter', 100, 500)

    model = MLPRegressor(
        hidden_layer_sizes=(hidden_layer_sizes,),
        alpha=alpha,
        batch_size=batch_size,
        max_iter=max_iter,
        random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_knn(trial, X_train, y_train):
    n_neighbors = trial.suggest_int('n_neighbors', 1, 50)
    weights = trial.suggest_categorical('weights', ['uniform', 'distance'])

    model = KNeighborsRegressor(
        n_neighbors=n_neighbors,
        weights=weights,
        n_jobs=1  # 在并行优化中，模型内部不使用并行
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_svr(trial, X_train, y_train):
    C = trial.suggest_loguniform('C', 1e-3, 1e3)
    gamma = trial.suggest_loguniform('gamma', 1e-3, 1e3)

    model = SVR(C=C, gamma=gamma, kernel='rbf')

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_xgb(trial, X_train, y_train):
    max_depth = trial.suggest_int('max_depth', 3, 10, step=1)
    n_estimators = trial.suggest_int('n_estimators', 10, 1000, step=10)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, step=0.01)
    subsample = trial.suggest_float('subsample', 0.5, 1.0, step=0.05)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0, step=0.05)
    min_child_weight = trial.suggest_int('min_child_weight', 1, 10, step=1)

    model = xgb.XGBRegressor(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        random_state=RANDOM_STATE,
        verbosity=0,
        n_jobs=1  # 在并行优化中，模型内部不使用并行
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_lgb(trial, X_train, y_train):
    max_depth = trial.suggest_int('max_depth', 3, 15, step=1)
    num_leaves = trial.suggest_int('num_leaves', 10, 200, step=1)
    n_estimators = trial.suggest_int('n_estimators', 10, 1000, step=10)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, step=0.01)
    bagging_fraction = trial.suggest_float('bagging_fraction', 0.5, 1.0, step=0.1)
    feature_fraction = trial.suggest_float('feature_fraction', 0.5, 1.0, step=0.1)
    min_data_in_leaf = trial.suggest_int('min_data_in_leaf', 5, 100)

    model = lgb.LGBMRegressor(
        max_depth=max_depth,
        num_leaves=num_leaves,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        bagging_fraction=bagging_fraction,
        feature_fraction=feature_fraction,
        min_data_in_leaf=min_data_in_leaf,
        random_state=RANDOM_STATE,
        verbose=-1,
        n_jobs=1  # 在并行优化中，模型内部不使用并行
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error')
    return scores.mean()


def objective_cat(trial, X_train, y_train):
    iterations = trial.suggest_int('iterations', 100, 2000, step=50)
    depth = trial.suggest_int('depth', 3, 10, step=1)
    l2_leaf_reg = trial.suggest_int('l2_leaf_reg', 1, 10, step=1)
    border_count = trial.suggest_int('border_count', 1, 20, step=1)
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.1, step=0.01)

    model = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        learning_rate=learning_rate,
        border_count=border_count,
        random_state=RANDOM_STATE,
        verbose=False,
        thread_count=1  # 在并行优化中，模型内部不使用并行
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='neg_mean_squared_error', error_score=np.nan)

    if np.isnan(scores).any():
        mean_score = scores.mean()
        if np.isnan(mean_score):
            return -1e6
    return scores.mean()


print("=" * 80)
print(f"全局参数设置:")
print(f"  测试集比例: {TEST_SIZE}")
print(f"  贝叶斯优化试验次数: {N_TRIALS}")
print(f"  并行计算核心数: {N_JOBS} (使用所有可用核心)")
print(f"  随机种子: {RANDOM_STATE}")
print("=" * 80)

# Store all results
all_results = {}
# Store prediction results for plotting
all_predictions = {}

# Process each dataset
for feature_name, file_path in data_files.items():
    print(f"\n{'=' * 60}")
    print(f"处理数据集: {feature_name}")
    print(f"文件路径: {file_path}")
    print(f"{'=' * 60}")

    # Load data
    dataset = pd.read_excel(file_path)
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    print(f"数据集大小: {len(dataset)} 个样本")
    print(f"特征数量: {X.shape[1]}")

    # Standardize data
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 每个数据集独立划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print(f"训练集大小: {X_train.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")

    # Store results for the current dataset
    all_results[feature_name] = {}
    # Initialize predictions dict for this dataset
    all_predictions[feature_name] = {}

    # Process each algorithm
    for alg_name, alg_info in algorithms.items():
        print(f"\n正在优化: {alg_name}")

        # 使用partial函数创建可序列化的目标函数
        objective_func = partial(alg_info['objective'], X_train=X_train, y_train=y_train)

        # 创建Optuna study并启用并行计算
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
        )

        try:
            # 使用并行优化，设置n_trials和n_jobs
            study.optimize(
                objective_func,
                n_trials=N_TRIALS,
                n_jobs=N_JOBS,
                show_progress_bar=False  # 避免并行时的进度条混乱
            )
        except Exception as e:
            print(f"  优化过程中出错: {e}")
            print(f"  跳过此算法在当前数据集上的评估。")
            all_results[feature_name][alg_name] = {
                'best_params': {},
                'train_r2': np.nan,
                'train_mse': np.nan,
                'train_mae': np.nan,
                'test_r2': np.nan,
                'test_mse': np.nan,
                'test_mae': np.nan,
                'cv_score': np.nan
            }
            all_predictions[feature_name][alg_name] = {
                'y_true': y_test,
                'y_pred': np.full_like(y_test, np.nan)
            }
            continue

        # Output best parameters only if optimization was successful
        if len(study.trials) > 0 and study.best_trial is not None:
            print(f'  最佳超参数: {study.best_params}')

            # Create final model based on algorithm type
            best_params = study.best_params.copy()

            if alg_name == 'KNN':
                # KNN does not support random_state
                final_model = alg_info['model_class'](**best_params)
            elif alg_name == 'SVR':
                final_model = alg_info['model_class'](**best_params)
            elif alg_name == 'XGBoost':
                best_params['verbosity'] = 0
                final_model = alg_info['model_class'](**best_params, random_state=RANDOM_STATE)
            elif alg_name == 'LightGBM':
                best_params['verbose'] = -1
                final_model = alg_info['model_class'](**best_params, random_state=RANDOM_STATE)
            elif alg_name == 'CatBoost':
                best_params['verbose'] = False
                final_model = alg_info['model_class'](**best_params, random_state=RANDOM_STATE)
            elif alg_name == 'AdaBoost':
                base_estimator_max_depth = best_params.pop('base_estimator_max_depth')
                base_estimator = DecisionTreeRegressor(
                    max_depth=base_estimator_max_depth,
                    random_state=RANDOM_STATE
                )
                final_model = AdaBoostRegressor(
                    estimator=base_estimator,
                    **best_params,
                    random_state=RANDOM_STATE
                )
            else:
                final_model = alg_info['model_class'](**best_params, random_state=RANDOM_STATE)

            # 恢复模型的并行设置（仅在最终训练时使用并行）
            if hasattr(final_model, 'n_jobs'):
                final_model.n_jobs = -1
            if hasattr(final_model, 'thread_count'):
                final_model.thread_count = -1

            # Train the model
            final_model.fit(X_train, y_train)

            # Evaluate the model performance on the test set
            test_r2 = final_model.score(X_test, y_test)
            pred_test = final_model.predict(X_test)
            test_mse = mean_squared_error(y_test, pred_test)
            test_mae = mean_absolute_error(y_test, pred_test)
            test_r2_calc = r2_score(y_test, pred_test)

            # Calculate training set performance
            pred_train = final_model.predict(X_train)
            train_r2 = r2_score(y_train, pred_train)
            train_mse = mean_squared_error(y_train, pred_train)
            train_mae = mean_absolute_error(y_train, pred_train)

            print(f'  训练集 R²: {train_r2:.4f}')
            print(f'  训练集 MSE: {train_mse:.4f}')
            print(f'  训练集 MAE: {train_mae:.4f}')
            print(f'  测试集 R²: {test_r2:.4f}')
            print(f'  测试集 MSE: {test_mse:.4f}')
            print(f'  测试集 MAE: {test_mae:.4f}')

            # Store results
            all_results[feature_name][alg_name] = {
                'best_params': study.best_params,
                'train_r2': train_r2,
                'train_mse': train_mse,
                'train_mae': train_mae,
                'test_r2': test_r2,
                'test_mse': test_mse,
                'test_mae': test_mae,
                'cv_score': study.best_value
            }
            # Store predictions
            all_predictions[feature_name][alg_name] = {
                'y_true': y_test,
                'y_pred': pred_test
            }
        else:
            # If no successful trials, create dummy result
            print(f'  未找到有效的超参数。')
            all_results[feature_name][alg_name] = {
                'best_params': {},
                'train_r2': np.nan,
                'train_mse': np.nan,
                'train_mae': np.nan,
                'test_r2': np.nan,
                'test_mse': np.nan,
                'test_mae': np.nan,
                'cv_score': np.nan
            }
            all_predictions[feature_name][alg_name] = {
                'y_true': y_test,
                'y_pred': np.full_like(y_test, np.nan)
            }

# Create DataFrame for Excel output
rows = []
for feature_name in data_files.keys():
    for alg_name in algorithms.keys():
        result = all_results[feature_name][alg_name]
        row = {
            'Dataset': feature_name,
            'Algorithm': alg_name,
            'Best_Params': str(result['best_params']),
            'Train_R2': result['train_r2'],
            'Train_MSE': result['train_mse'],
            'Train_MAE': result['train_mae'],
            'Test_R2': result['test_r2'],
            'Test_MSE': result['test_mse'],
            'Test_MAE': result['test_mae'],
            'CV_Score': result['cv_score']
        }
        rows.append(row)

df_results = pd.DataFrame(rows)

# Save to Excel
excel_filename = 'Algorithm_Performance_Comparison_Results.xlsx'
with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
    df_results.to_excel(writer, sheet_name='Full_Results', index=False)

    # Summarize by dataset
    for feature_name in data_files.keys():
        subset = df_results[df_results['Dataset'] == feature_name].copy()
        # Only sort if there are valid results (not all NaN)
        if not subset['Test_R2'].isna().all():
            subset = subset.sort_values('Test_R2', ascending=False)
        subset.to_excel(writer, sheet_name=f'{feature_name}_Sorted', index=False)

    # Save Prediction Results
    for feature_name in data_files.keys():
        for alg_name in algorithms.keys():
            pred_data = all_predictions[feature_name][alg_name]
            # Create a DataFrame with true and predicted values
            pred_df = pd.DataFrame({
                'True_Label': pred_data['y_true'],
                'Predicted_Value': pred_data['y_pred']
            })
            # Use a sheet name that combines dataset and algorithm, truncate if too long
            sheet_name = f"{feature_name[:10]}_{alg_name[:10]}_Pred"
            # Excel sheet names have a limit of 31 characters
            sheet_name = sheet_name[:31]
            pred_df.to_excel(writer, sheet_name=sheet_name, index=False)

print(f"\n结果已保存到 {excel_filename}")

# Generate comparison plots
# Filter out rows where Test_R2 is NaN before plotting
plot_df_results = df_results.dropna(subset=['Test_R2'])

if not plot_df_results.empty:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Performance Comparison of Different Algorithms on Datasets', fontsize=16)

    # 1. Test R2 comparison (grouped by dataset)
    if not plot_df_results['Test_R2'].isna().all():
        test_r2_data = []
        for feature_name in data_files.keys():
            for alg_name in algorithms.keys():
                if not np.isnan(all_results[feature_name][alg_name]['test_r2']):
                    test_r2_data.append({
                        'Dataset': feature_name,
                        'Algorithm': alg_name,
                        'Test_R2': all_results[feature_name][alg_name]['test_r2']
                    })

        if test_r2_data:  # Only plot if there is data
            test_r2_df = pd.DataFrame(test_r2_data)
            sns.barplot(data=test_r2_df, x='Dataset', y='Test_R2', hue='Algorithm', ax=axes[0, 0])
            axes[0, 0].set_title('Test Set R2 Comparison')
            axes[0, 0].tick_params(axis='x', rotation=45)

    # 2. Test R2 comparison (grouped by algorithm)
    if not plot_df_results['Test_R2'].isna().all():
        sns.barplot(data=plot_df_results, x='Algorithm', y='Test_R2', hue='Dataset', ax=axes[0, 1])
        axes[0, 1].set_title('Test Set R2 Comparison (by Algorithm)')
        axes[0, 1].tick_params(axis='x', rotation=45)

    # 3. Training vs Test R2 scatter plot
    train_test_data = []
    for feature_name in data_files.keys():
        for alg_name in algorithms.keys():
            if not (np.isnan(all_results[feature_name][alg_name]['train_r2']) or np.isnan(
                    all_results[feature_name][alg_name]['test_r2'])):
                train_test_data.append({
                    'Dataset': feature_name,
                    'Algorithm': alg_name,
                    'Train_R2': all_results[feature_name][alg_name]['train_r2'],
                    'Test_R2': all_results[feature_name][alg_name]['test_r2']
                })

    if train_test_data:  # Only plot if there is data
        train_test_df = pd.DataFrame(train_test_data)
        for feature_name in data_files.keys():
            subset = train_test_df[train_test_df['Dataset'] == feature_name]
            if not subset.empty:
                axes[1, 0].scatter(subset['Train_R2'], subset['Test_R2'], label=feature_name, alpha=0.7)
        axes[1, 0].plot([0, 1], [0, 1], 'r--', alpha=0.5)
        axes[1, 0].set_xlabel('Training R2')
        axes[1, 0].set_ylabel('Test R2')
        axes[1, 0].set_title('Training R2 vs Test R2')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

    # 4. Average algorithm performance comparison
    avg_r2_by_alg = {}
    for alg_name in algorithms.keys():
        valid_scores = [all_results[feature_name][alg_name]['test_r2'] for feature_name in data_files.keys() if
                        not np.isnan(all_results[feature_name][alg_name]['test_r2'])]
        if valid_scores:  # Only calculate if there are valid scores
            avg_r2 = np.mean(valid_scores)
            avg_r2_by_alg[alg_name] = avg_r2

    if avg_r2_by_alg:  # Only plot if there are valid averages
        avg_df = pd.DataFrame(list(avg_r2_by_alg.items()), columns=['Algorithm', 'Average_Test_R2'])
        sns.barplot(data=avg_df, x='Algorithm', y='Average_Test_R2', ax=axes[1, 1])
        axes[1, 1].set_title('Average Test Set R2 for Each Algorithm')
        axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('Algorithm_Performance_Comparison_Chart.png', dpi=300, bbox_inches='tight')
    # plt.show()
else:
    print("没有有效的测试集R²结果用于绘图。")

# Output summary results
print("\n" + "=" * 120)
print("Performance Comparison of All Algorithms on Different Datasets (Sorted by Test R2)")
print("=" * 120)
print(
    f"{'Dataset':<12} {'Algorithm':<15} {'Test_R2':<10} {'Train_R2':<10} {'Test_MSE':<12} {'Test_MAE':<10} {'Best_Params':<25}")
print("-" * 120)

# Sort results by Test R2 (excluding NaN values)
sorted_results = []
for feature_name in data_files.keys():
    for alg_name in algorithms.keys():
        r2 = all_results[feature_name][alg_name]['test_r2']
        if not np.isnan(r2):  # Only include results with valid R2
            sorted_results.append((feature_name, alg_name, r2))

sorted_results.sort(key=lambda x: x[2], reverse=True)

for feature_name, alg_name, r2 in sorted_results:
    result = all_results[feature_name][alg_name]
    if alg_name == 'RandomForest':
        param_str = f"n_est={result['best_params'].get('n_estimators', 'N/A')}, depth={result['best_params'].get('max_depth', 'N/A')}"
    elif alg_name == 'GradientBoosting':
        param_str = f"n_est={result['best_params'].get('n_estimators', 'N/A')}, lr={result['best_params'].get('learning_rate', 'N/A'):.3f}"
    elif alg_name == 'AdaBoost':
        param_str = f"n_est={result['best_params'].get('n_estimators', 'N/A')}, lr={result['best_params'].get('learning_rate', 'N/A'):.3f}"
    elif alg_name == 'MLP':
        param_str = f"hl={result['best_params'].get('hidden_layer_sizes', 'N/A')}, alpha={result['best_params'].get('alpha', 'N/A'):.2e}"
    elif alg_name == 'KNN':
        param_str = f"k={result['best_params'].get('n_neighbors', 'N/A')}, w={result['best_params'].get('weights', 'N/A')}"
    elif alg_name == 'SVR':
        param_str = f"C={result['best_params'].get('C', 'N/A'):.2e}, gamma={result['best_params'].get('gamma', 'N/A'):.2e}"
    elif alg_name == 'XGBoost':
        param_str = f"n_est={result['best_params'].get('n_estimators', 'N/A')}, lr={result['best_params'].get('learning_rate', 'N/A'):.3f}"
    elif alg_name == 'LightGBM':
        param_str = f"n_est={result['best_params'].get('n_estimators', 'N/A')}, lr={result['best_params'].get('learning_rate', 'N/A'):.3f}"
    elif alg_name == 'CatBoost':
        param_str = f"iter={result['best_params'].get('iterations', 'N/A')}, lr={result['best_params'].get('learning_rate', 'N/A'):.3f}"
    else:
        param_str = "..."

    print(
        f"{feature_name:<12} {alg_name:<15} {result['test_r2']:<10.4f} {result['train_r2']:<10.4f} {result['test_mse']:<12.4f} {result['test_mae']:<10.4f} {param_str:<25}")

# Output best algorithm for each dataset (only considering valid results)
print("\n" + "=" * 60)
print("Best Algorithm for Each Dataset")
print("=" * 60)
for feature_name in data_files.keys():
    # Get algorithms with valid test R2 for this feature set
    valid_algs = {alg: all_results[feature_name][alg]['test_r2'] for alg in algorithms.keys() if
                  not np.isnan(all_results[feature_name][alg]['test_r2'])}
    if valid_algs:
        best_alg = max(valid_algs, key=valid_algs.get)
        best_r2 = valid_algs[best_alg]
        print(f"{feature_name}: {best_alg} (R2 = {best_r2:.4f})")
    else:
        print(f"{feature_name}: 没有有效结果")

# Output average performance by algorithm (only considering valid results across datasets)
print("\n" + "=" * 60)
print("Average Performance by Algorithm (Across All Datasets, Valid Results Only)")
print("=" * 60)
for alg_name in algorithms.keys():
    valid_scores = [all_results[feature_name][alg_name]['test_r2'] for feature_name in data_files.keys() if
                    not np.isnan(all_results[feature_name][alg_name]['test_r2'])]
    if valid_scores:
        avg_r2 = np.mean(valid_scores)
        print(f"{alg_name}: 平均测试集 R² = {avg_r2:.4f}")
    else:
        print(f"{alg_name}: 没有有效结果")

print(f"\n图表已保存为 'Algorithm_Performance_Comparison_Chart.png'")
print(f"预测结果已保存在 '{excel_filename}' 的单独工作表中。")