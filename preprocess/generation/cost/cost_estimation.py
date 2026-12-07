import argparse
import json
from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm, t


def get_config():
    argparser = argparse.ArgumentParser() 
    argparser.add_argument('--read_path', type=Path)
    argparser.add_argument('--write_path', type=Path)
    argparser.add_argument('--estimate_types', type=str)

    return argparser.parse_args()

def normal_cli(theta_hat: float, se: float, alpha: float=0.05, z: float = -1):
    if z < 0: 
        if abs(alpha - 0.05) < 1e-12: 
            z = 1.959963984540054
        else:
            raise ValueError("z 값이 주어지지 않았습니다.")

    lower_bound = theta_hat - z * se 
    upper_bound = theta_hat + z * se 

    return lower_bound, upper_bound 

def mean_normal_cli(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    n = x.shape[0]

    theta_hat = x.mean() 
    s = x.std(ddof=1)
    se = s / sqrt(n)

    return theta_hat, se, normal_cli(theta_hat, se, alpha=alpha)

def t_ci_mean(x, alpha = 0.05):
    x = np.asarray(x, dtype=float)
    n = x.shape[0]

    xbar = x.mean()
    s = x.std(ddof=1)
    se = s / sqrt(n)

    df = n - 1 
    tcrit = t.ppf(1 - alpha / 2, df)

    lower_bound = xbar - tcrit * se
    upper_bound = xbar + tcrit * se 

    return xbar, se, (lower_bound, upper_bound)

def percentile_bootstrap_ci(
    x, statistic, alpha=0.05, B=2000, rng=None 
):
    x = np.asarray(x)
    n = x.shape[0]
    rng = np.random.default_rng(rng)

    theta_hat = statistic(x)

    boots = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]
        boots[b] = statistic(xb)

    lower_bound, upper_bound = np.quantile(boots, [alpha/2, 1 - alpha/2])

    return {
        "theta_hat": theta_hat, 
        "ci": (lower_bound, upper_bound),
        "boot_samples": boots.tolist()
    }

def bca_ci(
    x, statistic,
    alpha=0.05, B=5000,
    rng=None
):
    x = np.asarray(x)
    n = x.shape[0]
    rng = np.random.default_rng(rng)
    
    theta_hat = float(statistic(x))
    
    boots = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(statistic(x[idx]))
        
    p = np.mean(boots < theta_hat)
    eps = 1.0 / (B + 1.0)
    p = np.clip(p, eps, 1 - eps)
    z0 = norm.ppf(p)
    
    jack = np.empty(n, dtype=float)
    for i in range(n):
        jack[i] = float(statistic(np.delete(x, i)))
    jack_mean = jack.mean()
    u = jack_mean - jack 
    num = np.sum(u**3)
    den = (6.0 * np.sum(u ** 2) ** 1.5)
    a = num / den if den != 0 else 0.0 
    
    def adj_alpha(a_level: float) -> float:
        z = norm.ppf(a_level)
        w = z0 + z 
        denom = 1.0 - a * w
        denom = np.where(
            np.abs(denom) < 1e-12, np.sign(denom) * 1e-12, denom
        )
        z_adj = z0 + w / denom 
        
        return float(norm.cdf(z_adj))
    
    a1 = adj_alpha(alpha / 2)
    a2 = adj_alpha(1 - alpha / 2)
    
    lower_bound, upper_bound = np.quantile(boots, [a1, a2])
    
    return {
        "theta_hat": theta_hat, 
        "ci": (float(lower_bound), float(upper_bound)),
        "alpha_adj": (a1, a2),
        "z0": float(z0), "a": float(a),
        "boot_samples": boots.tolist()
    }

def read_jsonl(jl_path): 
    data = list() 
    lines = jl_path.read_text().strip().split('\n')
    for line in lines:
        js = json.loads(line)
        data.append(js)

    return data 

def write_json(js_path, data):
    with open(js_path, 'w', encoding='utf-8') as write_fp: 
        json.dump(data, write_fp, indent=2, ensure_ascii=False)

def main(config):
    data = read_jsonl(config.read_path)

    estimate_types = config.estimate_types.split(':')
    interval_dict = dict()
    for d_type in estimate_types:
        cur_data = [
          cur[d_type]  for cur in data
        ]

        interval_dict[d_type] = {
            'normal_conf_interval': mean_normal_cli(cur_data, alpha=0.05),
            'student_conf_interval': t_ci_mean(cur_data, alpha=0.05)[-1],
            'percentile_conf_interval': percentile_bootstrap_ci(cur_data, np.mean),
            'bca_conf_interval': bca_ci(cur_data, np.mean)
        }

    date_str = datetime.now().strftime('%Y%m%d-%H%M%S')
    write_path = config.read_path.parent / 'ci_estimates' / f'{date_str}.json'
    write_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(write_path, interval_dict)

if __name__ == "__main__":
    config = get_config()
    main(config)



        


