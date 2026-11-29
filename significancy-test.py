import numpy as np
from sklearn.covariance import MinCovDet
from typing import Union
import warnings
def significance_test_mcd_robust(self, signed_scores, sd_cutoff, assume_centered=False):
       """
       Performs robust significance testing on continuous scores (e.g. from spike train analysis).
       Uses MinCovDet to model the background noise and identify outliers.
       """
       # 1. Data Preparation
       signed_scores = np.array(signed_scores)
       signed_scores = np.nan_to_num(signed_scores) # Handle any NaNs from spike processing

       mean_score = np.mean(signed_scores)
       sd_score = np.std(signed_scores)

       # 2. Safety Check: If there is no variation in the scores, nothing is significant
       if sd_score < 1e-12:
           return np.array([], dtype=int)

       # 3. Z-score calculation
       # These are the standardized scores used for the robust outlier detection
       # A small epsilon (1e-15) is added to the denominator for numerical stability,
       # preventing division by an extremely small standard deviation.
       fitscore = (signed_scores - mean_score) / (sd_score + 1e-15)

       # 4. THE STABILITY FIX (Crucial for 'Not Full Rank' errors)
       # We add a tiny amount of 'jitter' to the Z-scores. 
       # This breaks the mathematical tie between nearly-identical scores,
       # making the covariance matrix 'Full Rank' without changing the actual science.
       fitscore_stable = fitscore + np.random.normal(0, 1e-11, size=fitscore.shape)

       # 5. Robust MCD Fitting Loop
       computed = False
       support_fraction = None
       cov = None

       while not computed:
          try:
               mcd_params = {'random_state': 1, 'assume_centered': assume_centered}
               if support_fraction is not None:
                  mcd_params['support_fraction'] = support_fraction

               # Use a context manager to suppress the 'not full rank' warning
               with warnings.catch_warnings():
                   warnings.filterwarnings("ignore", message=".*not full rank")
                   # We fit on the STABLE (jittered) scores
                   cov = MinCovDet(**mcd_params).fit(fitscore_stable.reshape(-1, 1))
        
               computed = True
        
          except Exception:
               # If MCD fails to converge, attempt to adjust the support fraction
               if support_fraction == 1 or (support_fraction is None and len(fitscore) < 2):
                   # FALLBACK: If MCD fails completely, use standard Gaussian statistics
                   # This ensures your pipeline never crashes.
                   class FallbackCov:
                       def __init__(self, mu, var):
                           self.location_ = mu.reshape(-1, 1)
                           self.covariance_ = var.reshape(-1, 1)
                   cov = FallbackCov(np.array([np.mean(fitscore)]), np.array([np.var(fitscore)]))
                   computed = True
               elif support_fraction is None:
                   n_samples = len(fitscore)
                   frac = int(np.ceil(0.5 * (n_samples + 2))) / n_samples
                   support_fraction = np.ceil(frac * 20) / 20
               else:
                   support_fraction += 0.05
                   if support_fraction > 1.0:
                       return np.array([], dtype=int)

       # 6. Extracting thresholds from the robust model
       mu_val = cov.location_.flatten()[0]
       var_val = cov.covariance_.flatten()[0]
       sd_val = np.sqrt(var_val)

       # Define thresholds in Z-score space
       left_z = mu_val - sd_cutoff * sd_val
       right_z = mu_val + sd_cutoff * sd_val

       # 7. Identify Insignificant Indices (The "Noise" Band)
       # Any score whose Z-score falls between [left_z, right_z] is considered background noise
       cutoff_indices = np.where((fitscore > left_z) & (fitscore < right_z))[0]

       # 8. Identify "Weak" Indices (The "Near-Zero" Band)
       # We convert the Z-thresholds back to the original scale of signed_scores
       # to find scores that are "near zero" and thus not strong signals.
       abs_left = left_z * sd_score + mean_score
       abs_right = right_z * sd_score + mean_score

       # Find scores that are caught between 0 and the thresholds
       if abs_left < 0 < abs_right:
           weak_mask = (signed_scores < 0) & (signed_scores > abs_left)
       elif abs_left > 0:
           weak_mask = (signed_scores > 0) & (signed_scores < abs_right)
       elif abs_right < 0:
           weak_mask = (signed_scores < 0) & (signed_scores > abs_left)
       else:
           weak_mask = np.zeros_like(signed_scores, dtype=bool)

       weaker_indices = np.where(weak_mask)[0]

       # 9. Final Assembly
       # Remove both the 'noise' (center of distribution) and the 'weak' (near-zero) values
       to_remove = np.union1d(cutoff_indices, weaker_indices)
       all_idx = np.arange(len(signed_scores))
       sig_idx = np.setdiff1d(all_idx, to_remove)

       if sig_idx.size == 0:
          return np.array([], dtype=int)

       # Sort by absolute magnitude of the original scores (Descending)
       return sig_idx[np.argsort(np.abs(signed_scores[sig_idx]))[::-1]]

