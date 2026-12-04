//! The probit model for a binary response,
//! [`Outcome::Probit`](crate::Outcome::Probit):
//!
//! ```text
//! y_i in {0, 1},   P(y_i = 1 | x_i) = Phi(beta_0 + f(x_i)),
//! f(x) = sum_{j=1}^m g(x; T_j, M_j),
//! ```
//!
//! with beta_0 ~ N(0, sigma_beta^2). At each sweep, a latent
//! z_i ~ N(beta_0 + f(x_i), 1) truncated to the side required by y_i is
//! drawn, then beta_0 is drawn from its Gaussian conditional, then the
//! mean ensemble is updated with z - beta_0 and unit variance. The
//! truncated draw uses Robert's (1995) exact exponential-rejection
//! algorithm.
//!
//! # Priors
//!
//! Cell means mu ~ N(0, sigma_mu^2) with sigma_mu = 3 / (k sqrt m) on the
//! latent scale, so that the prior on f(x) puts high probability on
//! [-3, 3] (Chipman, George and McCulloch 2010, s. 4; BART `pbart`). The
//! response is not scaled; the covariates are scaled as in the Gaussian
//! model. The structural priors (cells, active covariates, centres) are
//! those of the Gaussian model. An optional adaptive prior replaces the
//! fixed cell variance by tau^2 / m, with tau^2 ~ Inv-Gamma(a_tau, b_tau),
//! updated after each mean-ensemble sweep.
//!
//! # Intercept
//!
//! The intercept starts at Phi^-1((sum(y) + 0.5) / (n + 1)) and is then
//! sampled at every sweep; prevalence is not its prior mean. Setting
//! `estimate_intercept = false` fixes it at `offset`, or at zero when no
//! offset is given. The latent variance remains fixed at 1.
//!
//! # Correspondence
//!
//! With BART `pbart`: m = `ntree`, k = `k`, burn_in =
//! `nskip`, draws = `ndpost`, thinning = `keepevery`. The crate's defaults
//! are k = 3 and m = 200; `pbart` defaults to k = 2 and `ntree = 50`. With
//! the authors' script (`AddiVortes_Algorithm`): m = `m`, k = `k`,
//! sigma_c = `var`, omega = `Omega`, lambda_c = `lambda_rate`, burn_in =
//! `burn_in`, and draws is `max_iter - burn_in`.
//!
//! # Fitted model
//!
//! `predict` is the posterior mean of P(y = 1 | x) and `predict_draws` its
//! per-draw values; `predict_latent` is beta_0 + f(x) per draw;
//! `credible_interval` is on the probability scale; `log_likelihood` is the
//! Bernoulli log-likelihood; `prediction_interval` and `predict_variance`
//! return [`Error::NotApplicable`](crate::Error::NotApplicable);
//! `sigma` is empty; `in_sample_rmse` is the root Brier score of the
//! posterior-mean probabilities against the labels.
//!
//! # Input
//!
//! The response holds values in {0, 1} with both present; any other value
//! is [`Error::InvalidLabel`](crate::Error::InvalidLabel), a constant
//! response [`Error::DegenerateResponse`](crate::Error::DegenerateResponse).
//!

use crate::maths;
use crate::outcome::{OutcomeModel, RequiredData, Sigma2Mode};
use crate::rng::{self, Rng};
use crate::tessellation::Tessellation;

/// The probit outcome behind the [`OutcomeModel`] contract.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProbitOutcome {
    labels: Vec<f64>,
    intercept: f64,
    estimate_intercept: bool,
    sigma_beta: f64,
    fixed_offset: f64,
    adaptive_shrinkage: bool,
    a_tau: f64,
    b_tau: f64,
    tau_sq: f64,
}

impl ProbitOutcome {
    /// The half-width of the cell-mean prior on the latent scale:
    /// sigma_mu = 3 / (k sqrt m), so the prior on f puts high probability
    /// on [-3, 3] (Chipman, George and McCulloch 2010, s. 4).
    pub(crate) const CELL_PRIOR_HALF_WIDTH: f64 = 3.0;

    /// An outcome with its prior and fixed-offset settings.
    pub(crate) fn new(
        estimate_intercept: bool,
        sigma_beta: f64,
        fixed_offset: Option<f64>,
        adaptive_shrinkage: bool,
        a_tau: f64,
        b_tau: f64,
    ) -> Self {
        Self {
            labels: Vec::new(),
            intercept: fixed_offset.unwrap_or(0.0),
            estimate_intercept,
            sigma_beta,
            fixed_offset: fixed_offset.unwrap_or(0.0),
            adaptive_shrinkage,
            a_tau,
            b_tau,
            tau_sq: if a_tau > 1.0 {
                b_tau / (a_tau - 1.0)
            } else {
                b_tau / (a_tau + 1.0)
            },
        }
    }

    /// The current intercept of P(y = 1 | x) = Phi(beta_0 + f(x)).
    pub(crate) fn intercept(&self) -> f64 {
        self.intercept
    }

    /// The labels the latent response conditions on.
    pub(crate) fn labels(&self) -> &[f64] {
        &self.labels
    }

    /// Replace the labels; the caller validates them.
    pub(crate) fn set_labels(&mut self, y: &[f64]) {
        self.labels.copy_from_slice(y);
    }

    /// Gibbs update of tau^2 given the current cell means; returns the
    /// variance to use for each cell in the next ensemble sweep.
    pub(crate) fn update_global_shrinkage(
        &mut self,
        tessellations: &[Tessellation],
        rng: &mut Rng,
    ) -> Option<f64> {
        if !self.adaptive_shrinkage {
            return None;
        }
        let m = tessellations.len();
        // Linear-basis slopes use this same Gaussian variance.
        let n_mu: usize = tessellations
            .iter()
            .map(|t| t.mus().len() + t.betas.len())
            .sum();
        let sum_sq: f64 = tessellations
            .iter()
            .flat_map(|t| t.mus().iter().chain(&t.betas))
            .map(|mu| mu * mu)
            .sum();
        self.tau_sq = sample_global_variance(self.a_tau, self.b_tau, n_mu, m, sum_sq, rng);
        Some(self.tau_sq / m as f64)
    }

    /// The tau^2 draw for a kept draw, absent when the fixed prior is used.
    pub(crate) fn tau_sq(&self) -> Option<f64> {
        self.adaptive_shrinkage.then_some(self.tau_sq)
    }
}

fn sample_global_variance(
    a_tau: f64,
    b_tau: f64,
    n_mu: usize,
    m: usize,
    sum_sq: f64,
    rng: &mut Rng,
) -> f64 {
    let shape = a_tau + n_mu as f64 / 2.0;
    let scale = b_tau + m as f64 * sum_sq / 2.0;
    1.0 / rng::gamma(shape, 1.0 / scale, rng)
}

impl OutcomeModel for ProbitOutcome {
    fn required_data(&self) -> RequiredData {
        RequiredData::Binary
    }

    fn init(&mut self, y: &[f64]) {
        self.labels = y.to_vec();
        self.intercept = if self.estimate_intercept {
            let prevalence = (y.iter().sum::<f64>() + 0.5) / (y.len() as f64 + 1.0);
            maths::normal_quantile(prevalence)
        } else {
            self.fixed_offset
        };
    }

    fn draw_extra(&mut self, _y: &[f64], _total: &[f64], _precision: &[f64], _rng: &mut Rng) {}

    /// Draw z_i with its current intercept and ensemble mean. The
    /// intercept update and subtraction from the working response follow
    /// in `after_working_response`.
    fn working_response(
        &mut self,
        total: &[f64],
        _precision: &[f64],
        y: &mut [f64],
        rng: &mut Rng,
    ) {
        for ((slot, &label), &f) in y.iter_mut().zip(self.labels.iter()).zip(total) {
            let mean = f + self.intercept;
            let z = if label == 1.0 {
                mean + rng::truncated_standard_normal_above(-mean, rng)
            } else {
                mean - rng::truncated_standard_normal_above(mean, rng)
            };
            *slot = z;
        }
    }

    fn after_working_response(&mut self, total: &[f64], y: &mut [f64], rng: &mut Rng) {
        if self.estimate_intercept {
            self.intercept = sample_intercept(y, total, self.sigma_beta, rng);
        }
        for z in y {
            *z -= self.intercept;
        }
    }

    fn prior_only(&mut self, rng: &mut Rng) {
        if self.estimate_intercept {
            self.intercept = self.sigma_beta * rng::standard_normal(rng);
        }
    }

    fn weights(&self) -> Option<&[f64]> {
        None
    }

    fn sigma2_mode(&self) -> Sigma2Mode {
        Sigma2Mode::Fixed(1.0)
    }

    fn predictive_quantile(&self, _mean: f64, _sd: f64, _p: f64) -> Option<f64> {
        None
    }
}

fn sample_intercept(z: &[f64], f: &[f64], sigma_beta: f64, rng: &mut Rng) -> f64 {
    let variance = 1.0 / (z.len() as f64 + 1.0 / sigma_beta.powi(2));
    let mean = variance
        * z.iter()
            .zip(f)
            .map(|(&latent, &ensemble)| latent - ensemble)
            .sum::<f64>();
    mean + variance.sqrt() * rng::standard_normal(rng)
}

#[cfg(test)]
mod outcome_tests {
    use super::*;
    use crate::rng::chain_rng;

    #[test]
    fn the_probit_outcome_answers_the_contract() {
        let labels = [1.0, 0.0, 1.0];
        let mut outcome = ProbitOutcome::new(true, 1.0, None, false, 2.0, 1.0);
        outcome.init(&labels);
        assert!((maths::normal_cdf(outcome.intercept()) - 2.5 / 4.0).abs() < 1e-9);
        assert_eq!(
            ProbitOutcome::new(false, 1.0, Some(0.25), false, 2.0, 1.0).intercept(),
            0.25
        );
        assert_eq!(outcome.labels(), &labels);
        assert_eq!(outcome.required_data(), RequiredData::Binary);
        assert_eq!(outcome.sigma2_mode(), Sigma2Mode::Fixed(1.0));
        assert_eq!(outcome.weights(), None);
        assert_eq!(outcome.predictive_quantile(0.0, 1.0, 0.5), None);
        let mut rng = chain_rng(11);
        let mut y = vec![0.0; 3];
        outcome.working_response(&[0.0, 0.0, 0.0], &[1.0; 3], &mut y, &mut rng);
        for (z, &label) in y.iter().zip(&labels) {
            assert_eq!((*z > 0.0), label == 1.0);
        }
        outcome.set_labels(&[0.0, 1.0, 0.0]);
        assert_eq!(outcome.labels(), &[0.0, 1.0, 0.0]);
    }

    #[test]
    fn intercept_conditional_matches_its_gaussian_full_conditional() {
        let z = [0.2, 1.1, -0.4, 0.7];
        let f = [0.1, 0.5, 0.2, -0.3];
        let sigma_beta = 1.4_f64;
        let variance = 1.0 / (z.len() as f64 + 1.0 / sigma_beta.powi(2));
        let mean = variance * z.iter().zip(f).map(|(&zi, fi)| zi - fi).sum::<f64>();
        let mut rng = chain_rng(82);
        let n = 100_000;
        let draws: Vec<f64> = (0..n)
            .map(|_| sample_intercept(&z, &f, sigma_beta, &mut rng))
            .collect();
        let observed_mean = draws.iter().sum::<f64>() / n as f64;
        let observed_variance = draws
            .iter()
            .map(|value| (value - observed_mean).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!((observed_mean - mean).abs() < 0.015);
        assert!((observed_variance - variance).abs() < 0.015);
    }

    #[test]
    fn adaptive_global_variance_uses_the_inverse_gamma_full_conditional() {
        let (a_tau, b_tau, n_mu, m, sum_sq) = (2.0, 1.0, 5, 2, 1.5);
        let shape = a_tau + n_mu as f64 / 2.0;
        let scale = b_tau + m as f64 * sum_sq / 2.0;
        let expected_mean = scale / (shape - 1.0);
        let mut rng = chain_rng(912);
        let n = 20_000;
        let draws: Vec<f64> = (0..n)
            .map(|_| sample_global_variance(a_tau, b_tau, n_mu, m, sum_sq, &mut rng))
            .collect();
        assert!(draws.iter().all(|draw| draw.is_finite() && *draw > 0.0));
        let observed_mean = draws.iter().sum::<f64>() / n as f64;
        assert!((observed_mean - expected_mean).abs() < 0.03);
    }
}

#[cfg(test)]
mod tests {
    use crate::config::Config;
    use crate::data::Data;
    use crate::sampler::Sampler;
    use crate::tessellation::Tessellation;

    /// Posterior mean of mu for a cell with n1 ones and n0 zeros under
    /// p(mu | y) proportional to N(mu; 0, sigma_mu^2) Phi(mu)^n1
    /// (1 - Phi(mu))^n0, by the trapezium rule on [-8, 8]. Independent of
    /// the engine: the normal distribution function through `erfc`.
    fn quadrature_mean(n1: f64, n0: f64, sigma_mu_sq: f64) -> f64 {
        let phi = |m: f64| 0.5 * libm::erfc(-m * std::f64::consts::FRAC_1_SQRT_2);
        let steps = 40_000;
        let (lo, hi) = (-8.0_f64, 8.0_f64);
        let mut log_weights = Vec::with_capacity(steps + 1);
        let mut grid = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let m = lo + (hi - lo) * i as f64 / steps as f64;
            let lp = -0.5 * m * m / sigma_mu_sq + n1 * phi(m).ln() + n0 * (1.0 - phi(m)).ln();
            grid.push(m);
            log_weights.push(lp);
        }
        let max = log_weights
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = log_weights.iter().map(|lp| (lp - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        weights.iter().zip(&grid).map(|(w, m)| w * m).sum::<f64>() / total
    }

    fn batch_means_mcse(values: &[f64]) -> (f64, f64) {
        let batches = 200;
        let size = values.len() / batches;
        let means: Vec<f64> = (0..batches)
            .map(|k| values[k * size..(k + 1) * size].iter().sum::<f64>() / size as f64)
            .collect();
        let mean = means.iter().sum::<f64>() / batches as f64;
        let var =
            means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / (batches as f64 - 1.0);
        (mean, (var / batches as f64).sqrt())
    }

    /// On a fixed tessellation with c = 0 the chain is the Albert-Chib Gibbs
    /// sampler for independent cells; its mean of mu_k matches quadrature
    /// within 4 batch-means MCSE. With k = 3 and m = 1, sigma_mu^2 = 1.
    #[test]
    fn fixed_tessellation_posterior_matches_quadrature() {
        let n = 12;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64 - 0.5).collect();
        let labels: Vec<f64> = (0..n)
            .map(|i| if (i * 5) % 7 < 3 { 1.0 } else { 0.0 })
            .collect();
        let x = Data::new(xs, n, 1).unwrap();
        let config = Config::new()
            .with_outcome(crate::config::Outcome::probit())
            .with_offset(0.0)
            .with_m(1);
        for (centres, seed) in [(vec![-0.35, 0.0, 0.3], 31_u64), (vec![0.0], 32)] {
            let b = centres.len();
            let mut sampler = Sampler::pinned_prior(&config, &x, &labels, 1.0, seed).unwrap();
            assert_eq!(sampler.mean_sigma_mu_sq(), 1.0);
            sampler.fix_mean_tessellation(
                0,
                Tessellation {
                    centres: centres.into(),
                    dims: vec![0],
                    mus: vec![0.0; b],
                    betas: Vec::new(),
                    tau: None,
                },
            );
            let cells = sampler.mean_cells(0).to_vec();
            let mut n1 = vec![0.0; b];
            let mut n0 = vec![0.0; b];
            for (&cell, &label) in cells.iter().zip(&labels) {
                if label == 1.0 {
                    n1[cell] += 1.0;
                } else {
                    n0[cell] += 1.0;
                }
            }
            assert!(n1.iter().zip(&n0).all(|(a, z)| a + z > 0.0));

            for _ in 0..500 {
                sampler.conjugate_sweep();
            }
            let kept = 60_000;
            let mut mus: Vec<Vec<f64>> = vec![Vec::with_capacity(kept); b];
            for _ in 0..kept {
                sampler.conjugate_sweep();
                for (k, series) in mus.iter_mut().enumerate() {
                    series.push(sampler.tessellations()[0].mus()[k]);
                }
            }
            for k in 0..b {
                let reference = quadrature_mean(n1[k], n0[k], 1.0);
                let (mean, mcse) = batch_means_mcse(&mus[k]);
                assert!(
                    (mean - reference).abs() < 4.0 * mcse,
                    "mu_{k} {mean} vs {reference} +- {mcse}"
                );
            }
        }
    }
}
