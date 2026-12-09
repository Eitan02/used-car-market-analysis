"""Frozen regression models and their predictive distributions (GBP)."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy import linalg, stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

METHODS = ('baseline', 'ols', 'polynomial', 'ridge', 'lasso', 'gamma', 'bayesian', 'tree', 'random_forest', 'mlp')
VARIANCE_FLOOR = 1e-8
INTERVAL_COLUMNS = ('lower_80', 'upper_80', 'lower_95', 'upper_95')
VARIANCE_COLUMNS = ('noise_variance', 'coefficient_variance', 'predictive_variance')


def score_means(method, raw):
    raw = np.asarray(raw, dtype=float)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite model estimates.')
    if method in ('baseline', 'gamma'):
        if np.any(raw <= 0):
            raise ValueError('Positive-mean model returned a nonpositive estimate.')
        return raw.copy()
    return np.maximum(raw, 0.)


def point_metrics(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    return {'n': len(y), 'mae': float(mean_absolute_error(y, prediction)),
            'rmse': float(np.sqrt(mean_squared_error(y, prediction))),
            'r2': float(r2_score(y, prediction)) if len(y) >= 2 and np.ptp(y) > 0 else np.nan}


@dataclass
class GroupMeanBaseline:
    by_group: dict = field(default_factory=dict)
    by_manufacturer: dict = field(default_factory=dict)
    overall: float = 0.
    overall_n: int = 0

    def fit(self, frame):
        self.by_group = {key: (float(row['mean']), int(row['size'])) for key, row in frame.groupby(['manufacturer', 'year'])['price'].agg(['mean', 'size']).iterrows()}
        self.by_manufacturer = {key: (float(row['mean']), int(row['size'])) for key, row in frame.groupby('manufacturer')['price'].agg(['mean', 'size']).iterrows()}
        self.overall = float(frame['price'].mean())
        self.overall_n = len(frame)
        return self

    def predict_with_fallback(self, frame):
        result, levels = [], []
        for manufacturer, year in frame[['manufacturer', 'year']].itertuples(index=False, name=None):
            key = (manufacturer, year)
            if pd.notna(manufacturer) and pd.notna(year) and key in self.by_group:
                value, level = self.by_group[key][0], 'manufacturer_year'
            elif pd.notna(manufacturer) and manufacturer in self.by_manufacturer:
                value, level = self.by_manufacturer[manufacturer][0], 'manufacturer'
            else:
                value, level = self.overall, 'overall'
            result.append(value)
            levels.append(level)
        return np.asarray(result), levels

    def predict(self, frame):
        return self.predict_with_fallback(frame)[0]

    def lookup_table(self):
        rows = [dict(level='manufacturer_year', manufacturer=m, year=y, mean_price_gbp=v, n=n) for (m, y), (v, n) in self.by_group.items()]
        rows += [dict(level='manufacturer', manufacturer=m, year=None, mean_price_gbp=v, n=n) for m, (v, n) in self.by_manufacturer.items()]
        rows += [dict(level='overall', manufacturer=None, year=None, mean_price_gbp=self.overall, n=self.overall_n)]
        return pd.DataFrame(rows)


@dataclass
class StableOLS:
    """Minimum-norm least squares with an explicit relative singular-value cutoff."""
    rcond: float = 1e-10

    def fit(self, x, y):
        # Centering gives an unpenalized intercept and stable treatment of redundant dummies.
        xm, ym = x.mean(axis=0), float(np.mean(y))
        self.coef_, _, self.rank_, self.singular_ = linalg.lstsq(x-xm, y-ym, cond=self.rcond, lapack_driver='gelsd')
        self.intercept_ = ym - xm @ self.coef_
        return self

    def predict(self, x):
        return self.intercept_ + x @ self.coef_


def design_with_intercept(x):
    return np.column_stack((np.ones(len(x)), np.asarray(x, float)))


def bayesian_posterior(phi, y, alpha, noise_variance):
    if alpha <= 0 or noise_variance <= 0:
        raise ValueError('Positive prior precision and noise variance required.')
    phi, y = np.asarray(phi, float), np.asarray(y, float)
    return posterior_from_statistics(phi.T @ phi, phi.T @ y, alpha, noise_variance)


def posterior_from_statistics(gram, cross, alpha, noise_variance):
    if alpha <= 0 or noise_variance <= 0:
        raise ValueError('Positive prior precision and noise variance required.')
    identity = np.eye(len(cross))
    a = gram / noise_variance + alpha * identity
    factor = linalg.cho_factor(a, lower=True, check_finite=True)
    mean = linalg.cho_solve(factor, cross / noise_variance)
    cov = linalg.cho_solve(factor, identity)
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-8):
        raise ValueError('Posterior covariance is not symmetric.')
    cov = (cov + cov.T) / 2
    return mean, cov


@dataclass
class BayesianLinear:
    alpha: float
    noise_variance: float
    posterior_mean: np.ndarray
    posterior_covariance: np.ndarray

    def predict(self, x):
        return design_with_intercept(x) @ self.posterior_mean

    def predictive_distribution(self, x):
        z = design_with_intercept(x)
        mean = z @ self.posterior_mean
        coefficient = np.einsum('ij,ij->i', z @ self.posterior_covariance, z)
        if np.any(coefficient < -1e-7):
            raise ValueError('Negative posterior coefficient variance.')
        coefficient = np.maximum(coefficient, 0.)
        noise = np.full(len(z), self.noise_variance)
        total = coefficient + noise
        result = dict(noise_variance=noise, coefficient_variance=coefficient, predictive_variance=total)
        for level in (80, 95):
            radius = stats.norm.ppf((1 + level/100)/2) * np.sqrt(total)
            result[f'lower_{level}'] = mean-radius
            result[f'upper_{level}'] = mean+radius
        return result


def gamma_dispersion(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if np.any(mu <= 0) or np.any(y <= 0):
        raise ValueError('Gamma requires positive targets and means.')
    phi = float(np.mean(np.square((y-mu)/mu)))
    if not np.isfinite(phi):
        raise ValueError('Nonfinite Gamma dispersion.')
    return max(phi, VARIANCE_FLOOR)


def gamma_distribution(mu, dispersion, actual=None):
    mu = np.asarray(mu, float)
    if not np.isfinite(mu).all() or np.any(mu <= 0) or not np.isfinite(dispersion) or dispersion <= 0:
        raise ValueError('Invalid Gamma distribution parameters.')
    shape, scale = 1/dispersion, dispersion*mu
    result = {'predictive_variance': dispersion * mu**2}
    for level in (80, 95):
        tail = (1-level/100)/2
        result[f'lower_{level}'] = stats.gamma.ppf(tail, a=shape, scale=scale)
        result[f'upper_{level}'] = stats.gamma.ppf(1-tail, a=shape, scale=scale)
    if actual is not None:
        result['negative_log_density'] = -stats.gamma.logpdf(actual, a=shape, scale=scale)
    return result


@dataclass
class ModelBundle:
    method: str
    estimator: object
    preprocessor: object = None
    settings: dict = field(default_factory=dict)
    fit_seconds: float = 0.
    target_mean: float = 0.
    target_scale: float = 1.
    dispersion: float | None = None

    def raw_from_matrix(self, x):
        raw = np.asarray(self.estimator.predict(x), dtype=float)
        return raw*self.target_scale + self.target_mean if self.method == 'mlp' else raw

    def raw_predict(self, frame):
        if self.method == 'baseline':
            return self.estimator.predict(frame)
        return self.raw_from_matrix(self.preprocessor.transform(frame))

    def predict(self, frame, actual=None):
        x = frame if self.method == 'baseline' else self.preprocessor.transform(frame)
        raw = self.raw_from_matrix(x)
        result = {'raw_mean': raw, 'scored_mean': score_means(self.method, raw)}
        result.update({name: np.full(len(raw), np.nan) for name in (*INTERVAL_COLUMNS, *VARIANCE_COLUMNS, 'negative_log_density')})
        if self.method == 'gamma':
            result.update(gamma_distribution(raw, self.dispersion, actual))
        elif self.method == 'bayesian':
            result.update(self.estimator.predictive_distribution(x))
        return result


def prediction_table(bundle, frame, partition):
    actual = frame['price'].to_numpy(float)
    values = bundle.predict(frame, actual=actual)
    result = frame[['listing_id', 'group_id', 'manufacturer', 'year', 'mileage', 'fuelType', 'transmission']].copy()
    result['partition'], result['model'] = partition, bundle.method
    result['actual_price'] = actual
    for key, value in values.items():
        result[key] = value
    result['residual'] = actual-result['scored_mean']
    return result
