"""Model definitions. Hyperparameters and the random seed are fixed."""

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from xgboost import XGBRegressor

SEED = 42

XGB_PARAMS = dict(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED,
    n_jobs=-1,
)


def xgboost():
    """The primary model."""
    return XGBRegressor(**XGB_PARAMS)


def comparison_models():
    """The alternatives reported in the model comparison table."""
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    return {
        "Linear regression": LinearRegression(),
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1
        ),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=SEED
        ),
        "XGBoost": xgboost(),
        "Gaussian process": GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, random_state=SEED
        ),
        "Kernel ridge": KernelRidge(alpha=1.0, kernel="rbf"),
    }
