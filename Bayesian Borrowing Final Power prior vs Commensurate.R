library(coda)
library(rstan)
rstan_options(auto_write = TRUE)
library(parallel)
library(MASS)


## set initial values for historical studies and known values of current study
THETA_0    <- 0.5    # true historical mean = null value
XBAR_0     <- 0.5    # fixed historical sample mean
N_0        <- 60     # historical sample size
S2_0       <- 1.0    # historical variance (treated as known)
SIGMA2     <- 1.0    # current trial variance (known)
N          <- 30     # current trial sample size
NULL_VALUE <- THETA_0



# 1: MODELS IN STAN 

# Model 1. Ibrahim-Chen: alpha_0 = 1 (full borrowing)
ic_code <- "
data {
  real xbar;
  real xbar_0;
  real<lower=0> s2_0;
  real<lower=0> sigma2;
  int<lower=1> n;
  int<lower=1> n_0;
}
parameters {
  real mu;
}
model {
  mu   ~ normal(xbar_0, sqrt(s2_0 / n_0));
  xbar ~ normal(mu, sqrt(sigma2 / n));
}
"

# Model 2. Ibrahim-Chen, no borrowing, alpha_0=0
pp0_code <- "
data {
  real xbar;
  real<lower=0> sigma2;
  int<lower=1> n;
}
parameters {
  real mu;
}
model {
  xbar ~ normal(mu, sqrt(sigma2 / n));
}
"

# Model 3. Ibrahim Chen, partial borrowing: alpha_0 = 0.5 
pp05_code <- "
data {
  real xbar;
  real xbar_0;
  real<lower=0> s2_0;
  real<lower=0> sigma2;
  int<lower=1> n;
  int<lower=1> n_0;
}
parameters {
  real mu;
}
model {
  real alpha_0 = 0.5;  // half borrowing
  mu   ~ normal(xbar_0, sqrt(s2_0 / (alpha_0 * n_0)));
  xbar ~ normal(mu, sqrt(sigma2 / n));
}
"

# Model 4. MPP: alpha_0 ~ Beta(1,1)

mpp_code <- "
data {
  real xbar;
  real xbar_0;
  real<lower=0> s2_0;
  real<lower=0> sigma2;
  int<lower=1> n;
  int<lower=1> n_0;
}
parameters {
  real mu;
  real<lower=0, upper=1> alpha_0;
}
model {
  alpha_0 ~ beta(1, 1);
  mu ~ normal(xbar_0, sqrt(s2_0 / (alpha_0 * n_0)));
  xbar ~ normal(mu, sqrt(sigma2 / n));
}
"

# Model 5. LCPP

lcpp_code <- "
data {
  real xbar;
  real xbar_0;
  real<lower=0> s2_0;
  real<lower=0> sigma2;
  int<lower=1> n;
  int<lower=1> n_0;
}
parameters {
  real mu_raw;
  real<lower=0, upper=1> alpha_0;
  real<lower=log(0.001), upper=log(10)> log_prior_sd_comm;
}
transformed parameters {
  real prior_sd_comm = exp(log_prior_sd_comm);
  real prior_sd_hist = sqrt(s2_0 / (alpha_0 * n_0));
  real prior_sd      = sqrt(prior_sd_comm^2 + prior_sd_hist^2);
  real mu            = xbar_0 + prior_sd * mu_raw;
  real tau           = 1.0 / (prior_sd_comm^2);
  real log_tau       = log(tau);
  real g             = log1p_exp(log_tau - 1.0) + 1.0;
}
model {
  mu_raw             ~ std_normal();
  log_prior_sd_comm  ~ uniform(log(0.001), log(10));
  target += (g - 1)  * log(alpha_0) + log(g);
  xbar               ~ normal(mu, sqrt(sigma2 / n));
}
"

## Compile stan models 

mod_ic   <- stan_model(model_code = ic_code)
mod_pp0  <- stan_model(model_code = pp0_code)   
mod_pp05 <- stan_model(model_code = pp05_code) 
mod_mpp  <- stan_model(model_code = mpp_code)
mod_lcpp <- stan_model(model_code = lcpp_code)
cat("Done compiling.\n\n")




# 2. FUNCTION TO RUN 2000 MCMC FOR EACH MODEL

one_rep <- function(theta_true) {
  
  # generate fake dataset: draw 30 x and get xbar
  x    <- rnorm(N, theta_true, sqrt(SIGMA2))
  xbar <- mean(x)
  
  stan_data <- list(xbar   = xbar,  # stan data defined as parameters
                    xbar_0 = XBAR_0,
                    s2_0   = S2_0,
                    sigma2 = SIGMA2,
                    n      = N,
                    n_0    = N_0)
  
  # get_posteriors function do MCMC
  
  get_posterior <- function(compiled_mod, data=stan_data) {
    fit <- sampling(compiled_mod,
                    data    = data,
                    iter    = 4000,
                    warmup  = 2000,
                    chains  = 1,
                    refresh = 0)
    draws <- extract(fit)$mu
    c(mu_hat = mean(draws),
      ci_lo  = as.numeric(quantile(draws, 0.025)),
      ci_hi  = as.numeric(quantile(draws, 0.975)))
  }
  
  # define another get_posterior function for mpp to report alpha
  get_posterior_mpp <- function(compiled_mod) {
    fit <- sampling(compiled_mod,
                    data    = stan_data,
                    iter    = 4000,        
                    warmup  = 2000,        
                    chains  = 1,
                    refresh = 0)
    
    mu_draws      <- extract(fit)$mu
    alpha_draws<-extract(fit)$alpha_0
    
    c(mu_hat      = mean(mu_draws),
      ci_lo       = as.numeric(quantile(mu_draws, 0.025)),
      ci_hi       = as.numeric(quantile(mu_draws, 0.975)),
      alpha_hat = mean(alpha_draws),
      alpha_q025       = as.numeric(quantile(alpha_draws, 0.025)),
      alpha_q975     = as.numeric(quantile(alpha_draws, 0.975)))
  }  
  
  # define another get_posterior function for lcpp to report tau metrics
  get_posterior_lcpp <- function(compiled_mod) {
    fit <- sampling(compiled_mod,
                    data    = stan_data,
                    iter    = 4000,        
                    warmup  = 2000,        
                    chains  = 1,
                    refresh = 0,
                    control = list(adapt_delta   = 0.999,  # what is this
                                   max_treedepth = 15))
    
    mu_draws      <- extract(fit)$mu
    log_tau_draws <- extract(fit)$log_tau
    tau_draws     <- extract(fit)$tau
    alpha_draws<-extract(fit)$alpha_0
    
    c(mu_hat      = mean(mu_draws),
      ci_lo       = as.numeric(quantile(mu_draws, 0.025)),
      ci_hi       = as.numeric(quantile(mu_draws, 0.975)),
      log_tau_hat = mean(log_tau_draws),
      tau_hat     = mean(tau_draws),
      tau_q025    = as.numeric(quantile(tau_draws, 0.025)),
      tau_q975    = as.numeric(quantile(tau_draws, 0.975)),
    alpha_hat   = mean(alpha_draws),                             
    alpha_q025  = as.numeric(quantile(alpha_draws, 0.025)),     
    alpha_q975  = as.numeric(quantile(alpha_draws, 0.975)))   
  }
  
  
  ic   <- get_posterior(mod_ic)
  mpp  <- get_posterior_mpp(mod_mpp)
  lcpp <- get_posterior_lcpp(mod_lcpp)  
  pp05 <- get_posterior(mod_pp05, stan_data)         
  
  # Alpha_0 = 0 needs different data (no historical info)
  stan_data_nb <- list(xbar   = xbar,
                       sigma2 = SIGMA2,
                       n      = N)
  
  pp0  <- get_posterior(mod_pp0,  stan_data_nb)     # flat prior
  
  
  reject <- function(res) {  ## reject if parameter lies outside of CI generated by MCMC posterior
    as.integer(res["ci_lo"] > NULL_VALUE | res["ci_hi"] < NULL_VALUE)
  }
  
  # get vector of all parameters estimate and CI
  c(theta_true  = theta_true,
    rej_IC      = reject(ic),
    rej_MPP     = reject(mpp),
    rej_LCPP    = reject(lcpp),
    
    muhat_IC         = as.numeric(ic["mu_hat"]),
    muhat_IC_q025    = as.numeric(ic["ci_lo"]),
    muhat_IC_q975    = as.numeric(ic["ci_hi"]),
    
    muhat_MPP        = as.numeric(mpp["mu_hat"]),
    muhat_MPP_q025   = as.numeric(mpp["ci_lo"]),
    muhat_MPP_q975   = as.numeric(mpp["ci_hi"]),
    alpha_MPP        = as.numeric(mpp["alpha_hat"]),
    alpha_MPP_q025   = as.numeric(mpp["alpha_q025"]),
    alpha_MPP_q975   = as.numeric(mpp["alpha_q975"]),
    
    muhat_LCPP       = as.numeric(lcpp["mu_hat"]),
    muhat_LCPP_q025  = as.numeric(lcpp["ci_lo"]),
    muhat_LCPP_q975  = as.numeric(lcpp["ci_hi"]),
    log_tau_hat      = as.numeric(lcpp["log_tau_hat"]),
    tau_hat          = as.numeric(lcpp["tau_hat"]),
    tau_q025         = as.numeric(lcpp["tau_q025"]),
    tau_q975         = as.numeric(lcpp["tau_q975"]),
    alpha_LCPP        = as.numeric(lcpp["alpha_hat"]),
    alpha_LCPP_q025   = as.numeric(lcpp["alpha_q025"]),
    alpha_LCPP_q975   = as.numeric(lcpp["alpha_q975"]),
    
    muhat_PP0        = as.numeric(pp0["mu_hat"]),
    muhat_PP0_q025   = as.numeric(pp0["ci_lo"]),
    muhat_PP0_q975   = as.numeric(pp0["ci_hi"]),
    rej_PP0          = reject(pp0),
    
    muhat_PP05       = as.numeric(pp05["mu_hat"]),
    muhat_PP05_q025  = as.numeric(pp05["ci_lo"]),
    muhat_PP05_q975  = as.numeric(pp05["ci_hi"]),
    rej_PP05         = reject(pp05)
  )}




# 3. PARALLELIZING MCMC: Use 4 cores, pass stan models and initial vals and iteration function
# reduces computing speed from 2+ hours to around 30mins

n_cores <- 4
cl <- makeCluster(n_cores)

# Export constants and functions to each worker
clusterExport(cl, varlist = c(
  "THETA_0", "XBAR_0", "N_0", "S2_0", "SIGMA2", "N", "NULL_VALUE",
  "ic_code", "mpp_code", "lcpp_code",
  "pp0_code", "pp05_code","one_rep"
))

# Set reproducible seeds across workers
clusterSetRNGStream(cl, iseed = 123)     

# Each worker loads rstan and compiles models once
clusterEvalQ(cl, {
  library(rstan)
  rstan_options(auto_write = TRUE)
  options(mc.cores = 1)    # each worker uses 1 core
  mod_ic   <- stan_model(model_code = ic_code)
  mod_mpp  <- stan_model(model_code = mpp_code)
  mod_lcpp <- stan_model(model_code = lcpp_code)
  mod_pp0  <- stan_model(model_code = pp0_code)
  mod_pp05 <- stan_model(model_code = pp05_code) 
  NULL
})

cat("Cluster ready.\n\n")

# 4. SAFE WRAPPER: LLM recommended to prevent losing all data in event of a crash

safe_one_rep <- function(theta_true) {
  tryCatch(
    one_rep(theta_true),
    error = function(e) {
      warning("Rep failed: ", e$message)
      rep(NA, 28)
    }
  )
}

# Export safe_one_rep to workers too
clusterExport(cl, varlist = "safe_one_rep")   




# 5. RUN 4000 (2000 BURNIN) ITERATIONS OF THE ONE_REP FUNCTION FOR ALL 3 VALUES OF THETA

set.seed(123) # set seed
theta_scenarios <- c(THETA_0, THETA_0 + 0.3, THETA_0 + 0.6) # 3 borrowing scenarios
n_rep           <- 2000

results <- do.call(rbind, lapply(theta_scenarios, function(th) {
  
  cat("Running theta =", th,
      "(scenario", which(theta_scenarios == th), "of 3)\n")

  rep_list    <- vector("list", n_rep)
  results_raw <- parLapply(cl  = cl,
                           X   = rep_list,
                           fun = function(dummy) safe_one_rep(th))
  
  mat <- do.call(rbind, results_raw)
  df  <- as.data.frame(mat)
  
  saveRDS(df, file = paste0("results_theta_", th, ".rds"))   # NEW
  
  cat("  Rejection rates -> IC:", round(mean(df$rej_IC,   na.rm = TRUE), 3),
      " MPP:",                    round(mean(df$rej_MPP,  na.rm = TRUE), 3),
      " LCPP:",                   round(mean(df$rej_LCPP, na.rm = TRUE), 3),
      "\n\n")
  df
}))




# 6. STOP PARALLELIZATION
stopCluster(cl)




# 7. GET SUMMARY STATS: EXPECTED VALS AND CI OF EACH PARAMETER AND DIAGNOSTICS

compute_metrics <- function(df, theta_t) {
  
  sub <- df[round(df$theta_true, 8) == round(theta_t, 8), ]
  
  tau_mean     <- mean(sub$tau_hat,     na.rm = TRUE)
  tau_mean_lo  <- mean(sub$tau_q025,    na.rm = TRUE)
  tau_mean_hi  <- mean(sub$tau_q975,    na.rm = TRUE)
  log_tau_mean <- mean(sub$log_tau_hat, na.rm = TRUE)
  
  alpha_mean    <- mean(sub$alpha_MPP,      na.rm = TRUE)
  alpha_mean_lo <- mean(sub$alpha_MPP_q025, na.rm = TRUE)
  alpha_mean_hi <- mean(sub$alpha_MPP_q975, na.rm = TRUE)
  
  alpha_lcpp_mean    <- mean(sub$alpha_LCPP,      na.rm = TRUE)
  alpha_lcpp_mean_lo <- mean(sub$alpha_LCPP_q025, na.rm = TRUE)
  alpha_lcpp_mean_hi <- mean(sub$alpha_LCPP_q975, na.rm = TRUE)
  
  n_rep_sub <- nrow(sub)
  
  se_IC   <- sd(sub$muhat_IC,   na.rm = TRUE) / sqrt(n_rep_sub)
  se_MPP  <- sd(sub$muhat_MPP,  na.rm = TRUE) / sqrt(n_rep_sub)
  se_LCPP <- sd(sub$muhat_LCPP, na.rm = TRUE) / sqrt(n_rep_sub)
  
  mean_IC   <- mean(sub$muhat_IC,   na.rm = TRUE)
  mean_MPP  <- mean(sub$muhat_MPP,  na.rm = TRUE)
  mean_LCPP <- mean(sub$muhat_LCPP, na.rm = TRUE)
  
  mean_PP0   <- mean(sub$muhat_PP0,  na.rm = TRUE)
  mean_PP05  <- mean(sub$muhat_PP05, na.rm = TRUE)
  se_PP0     <- sd(sub$muhat_PP0,    na.rm = TRUE) / sqrt(n_rep_sub)
  se_PP05    <- sd(sub$muhat_PP05,   na.rm = TRUE) / sqrt(n_rep_sub)
  
  data.frame(
    theta_true    = theta_t,
    scenario      = ifelse(theta_t == THETA_0,
                           "TIER (theta=theta_0)",
                           paste0("Power (theta=theta_0+",
                                  round(theta_t - THETA_0, 1), ")")),
    model        = c("PP(a=0)", "PP(a=0.5)", "PP(a=1)", "MPP", "LCPP"),
    
    rej_rate     = c(mean(sub$rej_PP0,  na.rm = TRUE),
                     mean(sub$rej_PP05, na.rm = TRUE),
                     mean(sub$rej_IC,   na.rm = TRUE),
                     mean(sub$rej_MPP,  na.rm = TRUE),
                     mean(sub$rej_LCPP, na.rm = TRUE)),
    
    mean_mu      = c(mean_PP0, mean_PP05, mean_IC, mean_MPP, mean_LCPP),
    
    mean_CI_low  = c(mean(sub$muhat_PP0_q025,  na.rm = TRUE),
                     mean(sub$muhat_PP05_q025, na.rm = TRUE),
                     mean(sub$muhat_IC_q025,   na.rm = TRUE),
                     mean(sub$muhat_MPP_q025,  na.rm = TRUE),
                     mean(sub$muhat_LCPP_q025, na.rm = TRUE)),
    
    mean_CI_high = c(mean(sub$muhat_PP0_q975,  na.rm = TRUE),
                     mean(sub$muhat_PP05_q975, na.rm = TRUE),
                     mean(sub$muhat_IC_q975,   na.rm = TRUE),
                     mean(sub$muhat_MPP_q975,  na.rm = TRUE),
                     mean(sub$muhat_LCPP_q975, na.rm = TRUE)),
    
    bias         = c(mean_PP0  - theta_t,
                     mean_PP05 - theta_t,
                     mean_IC   - theta_t,
                     mean_MPP  - theta_t,
                     mean_LCPP - theta_t),
    
    MSE          = c(mean((sub$muhat_PP0  - theta_t)^2, na.rm = TRUE),
                     mean((sub$muhat_PP05 - theta_t)^2, na.rm = TRUE),
                     mean((sub$muhat_IC   - theta_t)^2, na.rm = TRUE),
                     mean((sub$muhat_MPP  - theta_t)^2, na.rm = TRUE),
                     mean((sub$muhat_LCPP - theta_t)^2, na.rm = TRUE)),
    
    CI_on_mean_mu = c(
      paste0("(", round(mean_PP0  - 1.96*se_PP0,  3), ", ",
             round(mean_PP0  + 1.96*se_PP0,  3), ")"),
      paste0("(", round(mean_PP05 - 1.96*se_PP05, 3), ", ",
             round(mean_PP05 + 1.96*se_PP05, 3), ")"),
      paste0("(", round(mean_IC   - 1.96*se_IC,   3), ", ",
             round(mean_IC   + 1.96*se_IC,   3), ")"),
      paste0("(", round(mean_MPP  - 1.96*se_MPP,  3), ", ",
             round(mean_MPP  + 1.96*se_MPP,  3), ")"),
      paste0("(", round(mean_LCPP - 1.96*se_LCPP, 3), ", ",
             round(mean_LCPP + 1.96*se_LCPP, 3), ")")),
    
    mean_alpha = c(NA, NA, NA, alpha_mean, alpha_lcpp_mean),
    
    alpha_CI   = c(NA, NA, NA,
                   paste0("(", round(alpha_mean_lo,    3),
                          ", ", round(alpha_mean_hi,    3), ")"),
                   paste0("(", round(alpha_lcpp_mean_lo, 3),
                          ", ", round(alpha_lcpp_mean_hi, 3), ")")),
    
    mean_tau     = c(NA, NA, NA, NA, tau_mean),
    mean_log_tau = c(NA, NA, NA, NA, log_tau_mean),
    tau_CI       = c(NA, NA, NA, NA,
                     paste0("(", round(tau_mean_lo, 2),
                            ", ", round(tau_mean_hi, 2), ")")))
}

metrics <- do.call(rbind,
                   lapply(theta_scenarios, compute_metrics, df = results))

metrics[ , c("rej_rate", "bias", "MSE")] <-
  round(metrics[ , c("rej_rate", "bias", "MSE")], 4)



# Print results

print(metrics, row.names = FALSE)

# Save results in case
saveRDS(list(results = results, metrics = metrics),
        file = "lcpp_simulation_results.rds")
cat("\nResults saved to lcpp_simulation_results.rds\n")




# 8. PLOTS FOR EASIER UNDERSTANDING OF DATA (code generated by LLM)

cols   <- c("blue", "orange", "red")
labels <- c("theta=0.5 (no drift)",
            "theta=0.8 (moderate drift)",
            "theta=1.1 (large drift)")

fits_mpp  <- list()
fits_lcpp <- list()
mpp_draws  <- list()
lcpp_draws <- list()


# RUN ILLUSTRATION FITS — 4 chains, one per scenario
for (th in theta_scenarios) {
  
  
  stan_data_rep <- list(xbar   = th,
                        xbar_0 = XBAR_0,
                        s2_0   = S2_0,
                        sigma2 = SIGMA2,
                        n      = N,
                        n_0    = N_0)
  
  # MPP
  fit_m <- sampling(mod_mpp,
                    data    = stan_data_rep,
                    iter    = 4000,
                    warmup  = 2000,
                    chains  = 4,
                    refresh = 0)
  
  fits_mpp[[as.character(th)]] <- fit_m
  
  mpp_draws[[as.character(th)]] <- list(
    mu      = extract(fit_m)$mu,
    alpha_0 = extract(fit_m)$alpha_0
  )
  
  cat("MPP R-hat (theta =", th, "):\n")
  print(gelman.diag(As.mcmc.list(fit_m, pars = c("mu", "alpha_0"))))
  
  # LCPP
  fit_l <- sampling(mod_lcpp,
                    data    = stan_data_rep,
                    iter    = 4000,
                    warmup  = 2000,
                    chains  = 4,
                    refresh = 0,
                    control = list(adapt_delta   = 0.999,
                                   max_treedepth = 15))
  
  fits_lcpp[[as.character(th)]] <- fit_l
  
  lcpp_draws[[as.character(th)]] <- list(
    mu      = extract(fit_l)$mu,
    alpha_0 = extract(fit_l)$alpha_0,
    tau     = extract(fit_l)$tau,
    log_tau = extract(fit_l)$log_tau
  )
  
  cat("LCPP diagnostics (theta =", th, "):\n")
  check_hmc_diagnostics(fit_l)
  print(gelman.diag(As.mcmc.list(fit_l,
                                 pars = c("mu", "alpha_0", "log_tau"))))
}


## 1. MPP Posterior 

# ── 1a. Marginal posterior of alpha_0 (MPP) ───────────────────
dens_alpha_mpp <- lapply(theta_scenarios, function(th) {
  density(mpp_draws[[as.character(th)]]$alpha_0, from = 0, to = 1)
})
ylim_max <- max(sapply(dens_alpha_mpp, function(d) max(d$y))) * 1.1

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))
plot(dens_alpha_mpp[[1]],
     main = "MPP: Posterior of alpha_0 by drift scenario",
     xlab = expression(alpha[0]),
     ylab = "Density",
     xlim = c(0, 1), ylim = c(0, ylim_max),
     col  = cols[1], lwd = 2)
for (i in 2:3) lines(dens_alpha_mpp[[i]], col = cols[i], lwd = 2)
abline(v = 1, col = "black", lty = 2, lwd = 1)
abline(v = 0, col = "black", lty = 2, lwd = 1)
for (i in 1:3) {
  a_mean <- mean(mpp_draws[[as.character(theta_scenarios[i])]]$alpha_0)
  abline(v = a_mean, col = cols[i], lty = 3, lwd = 1)
  text(a_mean, ylim_max * (0.9 - 0.1*i),
       labels = round(a_mean, 2), col = cols[i], cex = 0.8)
}
legend("topleft", legend = labels, col = cols, lwd = 2, bty = "n")


# ── 1b. Marginal posterior of mu (MPP) ────────────────────────
dens_mu_mpp <- lapply(theta_scenarios, function(th) {
  density(mpp_draws[[as.character(th)]]$mu)
})
ylim_max <- max(sapply(dens_mu_mpp, function(d) max(d$y))) * 1.1
xlim_all <- range(sapply(dens_mu_mpp, function(d) range(d$x)))

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))
plot(dens_mu_mpp[[1]],
     main = "MPP: Posterior of mu by drift scenario",
     xlab = expression(mu), ylab = "Density",
     xlim = xlim_all, ylim = c(0, ylim_max),
     col  = cols[1], lwd = 2)
for (i in 2:3) lines(dens_mu_mpp[[i]], col = cols[i], lwd = 2)
abline(v = XBAR_0, col = "darkgreen", lwd = 2, lty = 2)
for (i in 1:3) abline(v = theta_scenarios[i], col = cols[i], lty = 3, lwd = 1)
legend("topright",
       legend = c(labels, paste0("Historical mean (", XBAR_0, ")")),
       col    = c(cols, "darkgreen"),
       lty    = c(1, 1, 1, 2), lwd = 2, bty = "n")


# ── 1c. Joint posterior of (mu, alpha_0) — MPP ────────────────
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
for (i in 1:3) {
  th      <- theta_scenarios[i]
  mu_d    <- mpp_draws[[as.character(th)]]$mu
  alpha_d <- mpp_draws[[as.character(th)]]$alpha_0
  
  plot(alpha_d, mu_d,
       pch  = 16,
       col  = adjustcolor(cols[i], alpha.f = 0.05),
       main = paste0("MPP: Joint posterior\ntheta=", th),
       xlab = expression(alpha[0]), ylab = expression(mu),
       xlim = c(0, 1), ylim = c(0, 1.5))
  abline(v = mean(alpha_d), col = "black", lty = 2)
  abline(h = mean(mu_d),    col = "black", lty = 2)
  abline(h = th,            col = cols[i], lwd = 2)
  abline(h = XBAR_0,        col = "darkgreen", lwd = 1, lty = 3)
  
  kde <- MASS::kde2d(alpha_d, mu_d, n = 50)
  contour(kde, add = TRUE, col = "black", nlevels = 5)
}


# ── 1d. Distribution of posterior mean alpha_0 across reps (MPP) ──
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
for (i in 1:3) {
  th  <- theta_scenarios[i]
  sub <- results[round(results$theta_true, 8) == th, ]
  hist(sub$alpha_MPP,
       breaks = 40,
       main   = paste0("MPP: Mean alpha_0 across reps\ntheta=", th),
       xlab   = expression(bar(alpha)[0]),
       col    = cols[i], border = "white", freq = FALSE)
  abline(v = mean(sub$alpha_MPP, na.rm = TRUE), col = "black", lwd = 2)
  text(x      = mean(sub$alpha_MPP, na.rm = TRUE),
       y      = par("usr")[4] * 0.9,
       labels = paste("Mean =", round(mean(sub$alpha_MPP, na.rm = TRUE), 3)),
       pos = 4, cex = 0.9)
}


# 2. LCPP 

# ── 2a. Marginal posterior of log(tau) ────────────────────────
dens_logtau <- lapply(theta_scenarios, function(th) {
  density(lcpp_draws[[as.character(th)]]$log_tau)
})
xlim_all <- range(sapply(dens_logtau, function(d) range(d$x)))
ylim_max <- max(sapply(dens_logtau,  function(d) max(d$y))) * 1.1

labels_tau <- c("theta=0.5 (no drift)     -> large tau",
                "theta=0.8 (moderate)     -> medium tau",
                "theta=1.1 (large drift)  -> small tau")

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))
plot(dens_logtau[[1]],
     main = "LCPP: Posterior of log(tau) by drift scenario",
     xlab = expression(log(tau)), ylab = "Density",
     xlim = xlim_all, ylim = c(0, ylim_max),
     col  = cols[1], lwd = 2)
for (i in 2:3) lines(dens_logtau[[i]], col = cols[i], lwd = 2)
for (i in 1:3) {
  lt_mean <- mean(lcpp_draws[[as.character(theta_scenarios[i])]]$log_tau)
  abline(v = lt_mean, col = cols[i], lty = 3, lwd = 1)
  text(lt_mean, ylim_max * (0.95 - 0.1*i),
       labels = paste0("E[log tau]=", round(lt_mean, 1)),
       col = cols[i], cex = 0.8, pos = 4)
}
abline(v = 0, col = "black", lty = 2, lwd = 1)
text(0, ylim_max * 0.5, labels = "tau=1\n(g boundary)", pos = 4, cex = 0.7)
legend("topright", legend = labels_tau, col = cols, lwd = 2, bty = "n")


# ── 2b. Posterior of tau (capped at 99th percentile) ──────────
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
for (i in 1:3) {
  th    <- theta_scenarios[i]
  tau_d <- lcpp_draws[[as.character(th)]]$tau
  tau_cap <- quantile(tau_d, 0.99)
  hist(tau_d[tau_d < tau_cap],
       breaks = 60,
       main   = paste0("LCPP: Posterior of tau\ntheta=", th),
       xlab   = expression(tau),
       col    = cols[i], border = "white", freq = FALSE)
  abline(v = mean(tau_d),   col = "black", lwd = 2)
  abline(v = median(tau_d), col = "black", lwd = 2, lty = 2)
  legend("topright",
         legend = c(paste("Mean =",   round(mean(tau_d),   1)),
                    paste("Median =", round(median(tau_d), 1))),
         lty = c(1, 2), lwd = 2, bty = "n", cex = 0.8)
}


# ── 2c. Marginal posterior of alpha_0 (LCPP) ──────────────────
dens_alpha_lcpp <- lapply(theta_scenarios, function(th) {
  density(lcpp_draws[[as.character(th)]]$alpha_0, from = 0, to = 1)
})
ylim_max <- max(sapply(dens_alpha_lcpp, function(d) max(d$y))) * 1.1

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))
plot(dens_alpha_lcpp[[1]],
     main = "LCPP: Posterior of alpha_0 by drift scenario",
     xlab = expression(alpha[0]), ylab = "Density",
     xlim = c(0, 1), ylim = c(0, ylim_max),
     col  = cols[1], lwd = 2)
for (i in 2:3) lines(dens_alpha_lcpp[[i]], col = cols[i], lwd = 2)
abline(v = 1, col = "black", lty = 2, lwd = 1)
abline(v = 0, col = "black", lty = 2, lwd = 1)
for (i in 1:3) {
  a_mean <- mean(lcpp_draws[[as.character(theta_scenarios[i])]]$alpha_0)
  abline(v = a_mean, col = cols[i], lty = 3, lwd = 1)
  text(a_mean, ylim_max * (0.9 - 0.1*i),
       labels = round(a_mean, 2), col = cols[i], cex = 0.8)
}
legend("topleft", legend = labels, col = cols, lwd = 2, bty = "n")


# ── 2d. MPP vs LCPP alpha_0 side by side ──────────────────────
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
for (i in 1:3) {
  th <- theta_scenarios[i]
  d_mpp_a  <- density(mpp_draws[[as.character(th)]]$alpha_0,
                      from = 0, to = 1)
  d_lcpp_a <- density(lcpp_draws[[as.character(th)]]$alpha_0,
                      from = 0, to = 1)
  ylim_top <- max(d_mpp_a$y, d_lcpp_a$y) * 1.15
  
  plot(d_mpp_a,
       main = paste0("alpha_0: MPP vs LCPP\ntheta=", th),
       xlab = expression(alpha[0]), ylab = "Density",
       xlim = c(0, 1), ylim = c(0, ylim_top),
       col  = "orange", lwd = 2)
  lines(d_lcpp_a, col = "blue", lwd = 2, lty = 2)
  
  mpp_mean  <- mean(mpp_draws[[as.character(th)]]$alpha_0)
  lcpp_mean <- mean(lcpp_draws[[as.character(th)]]$alpha_0)
  abline(v = mpp_mean,  col = "orange", lty = 3, lwd = 1)
  abline(v = lcpp_mean, col = "blue",   lty = 3, lwd = 1)
  
  legend("topleft",
         legend = c(paste0("MPP  mean=",  round(mpp_mean,  2)),
                    paste0("LCPP mean=", round(lcpp_mean, 2))),
         col = c("orange", "blue"), lty = c(1, 2), lwd = 2,
         bty = "n", cex = 0.9)
}


# ── 2e. Distribution of posterior mean alpha_0 across reps (LCPP) ──
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))
for (i in 1:3) {
  th  <- theta_scenarios[i]
  sub <- results[round(results$theta_true, 8) == th, ]
  hist(sub$alpha_LCPP,
       breaks = 40,
       main   = paste0("LCPP: Mean alpha_0 across reps\ntheta=", th),
       xlab   = expression(bar(alpha)[0]),
       col    = cols[i], border = "white", freq = FALSE)
  abline(v = mean(sub$alpha_LCPP, na.rm = TRUE), col = "black", lwd = 2)
  text(x      = mean(sub$alpha_LCPP, na.rm = TRUE),
       y      = par("usr")[4] * 0.9,
       labels = paste("Mean =", round(mean(sub$alpha_LCPP, na.rm = TRUE), 3)),
       pos = 4, cex = 0.9)
}

# 1/tau estimate and CI range 
# ── Posterior of 1/tau by drift scenario (x axis fixed 0 to 4) ──

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))

inv_tau_draws <- lapply(theta_scenarios, function(th) {
  inv_tau <- 1 / lcpp_draws[[as.character(th)]]$tau
  inv_tau[inv_tau <= 4]          # keep only values within plotting range
})

dens_inv_tau <- lapply(inv_tau_draws, function(d) {
  density(d, from = 0, to = 4)   # evaluate density only on [0, 4]
})

ylim_max <- max(sapply(dens_inv_tau, function(d) max(d$y))) * 1.1

plot(dens_inv_tau[[1]],
     main = "LCPP: Posterior of 1/tau by drift",
     xlab = expression(1/tau),
     ylab = "Density",
     xlim = c(0, 4),
     ylim = c(0, ylim_max),
     col  = cols[1], lwd = 2)

for (i in 2:3) lines(dens_inv_tau[[i]], col = cols[i], lwd = 2)

for (i in 1:3) {
  th       <- theta_scenarios[i]
  inv_mean <- mean(1 / lcpp_draws[[as.character(th)]]$tau)
  abline(v = inv_mean, col = cols[i], lty = 3, lwd = 1)
  text(inv_mean,
       ylim_max * (0.95 - 0.12*i),
       labels = paste0("mean=", round(inv_mean, 3)),
       col    = cols[i], cex = 0.8, pos = 4)
}

abline(v = 0, col = "black", lty = 2, lwd = 1)

legend("topright",
       legend = c("theta=0.5  no drift",
                  "theta=0.8  moderate drift",
                  "theta=1.1  large drift"),
       col = cols, lwd = 2, bty = "n")


# 3. Mu posterior dist

model_names <- c("PP(a=0)", "PP(a=0.5)", "PP(a=1)", "MPP", "LCPP")
model_cols  <- c("gray50", "darkgray", "red", "orange", "blue")
model_lty   <- c(2, 2, 1, 1, 4)
n_models    <- length(model_names)

for (i in 1:3) {
  th       <- theta_scenarios[i]
  xbar_rep <- th
  
  # ── Analytical posteriors ─────────────────────────────────────
  pp0_post_mean <- xbar_rep
  pp0_post_sd   <- sqrt(SIGMA2 / N)
  
  pp05_prior_prec <- (0.5 * N_0) / S2_0
  data_prec       <- N / SIGMA2
  pp05_post_prec  <- pp05_prior_prec + data_prec
  pp05_post_mean  <- (pp05_prior_prec * XBAR_0 + data_prec * xbar_rep) /
    pp05_post_prec
  pp05_post_sd    <- sqrt(1 / pp05_post_prec)
  
  ic_prior_prec <- N_0 / S2_0
  ic_post_prec  <- ic_prior_prec + data_prec
  ic_post_mean  <- (ic_prior_prec * XBAR_0 + data_prec * xbar_rep) /
    ic_post_prec
  ic_post_sd    <- sqrt(1 / ic_post_prec)
  
  # ── Posterior means ───────────────────────────────────────────
  means <- c(pp0_post_mean,
             pp05_post_mean,
             ic_post_mean,
             mean(mpp_draws[[as.character(th)]]$mu),
             mean(lcpp_draws[[as.character(th)]]$mu))
  
  # ── 95% CIs ──────────────────────────────────────────────────
  cis <- rbind(
    qnorm(c(0.025, 0.975), pp0_post_mean,  pp0_post_sd),
    qnorm(c(0.025, 0.975), pp05_post_mean, pp05_post_sd),
    qnorm(c(0.025, 0.975), ic_post_mean,   ic_post_sd),
    quantile(mpp_draws[[as.character(th)]]$mu,  c(0.025, 0.975)),
    quantile(lcpp_draws[[as.character(th)]]$mu, c(0.025, 0.975))
  )
  # cis is n_models x 2: column 1 = lower, column 2 = upper
  
  # ── Grid wide enough for both panels ─────────────────────────
  x_grid <- seq(
    min(cis[, 1]) - 0.1,
    max(cis[, 2]) + 0.1,
    length.out = 500)
  
  # ── Densities ─────────────────────────────────────────────────
  d_pp0  <- dnorm(x_grid, pp0_post_mean,  pp0_post_sd)
  d_pp05 <- dnorm(x_grid, pp05_post_mean, pp05_post_sd)
  d_ic   <- dnorm(x_grid, ic_post_mean,   ic_post_sd)
  d_mpp  <- density(mpp_draws[[as.character(th)]]$mu,
                    from = min(x_grid), to = max(x_grid), n = 512)
  d_lcpp <- density(lcpp_draws[[as.character(th)]]$mu,
                    from = min(x_grid), to = max(x_grid), n = 512)
  
  ylim_top <- max(d_pp0, d_pp05, d_ic, d_mpp$y, d_lcpp$y) * 1.15
  
  # ── Layout: 2 rows, heights 3:2 so density gets more space ───
  layout(matrix(c(1, 2), nrow = 2), heights = c(3, 2))
  par(mar = c(2, 4, 4, 2))   # top panel: small bottom margin
  
  # ════════════════════════════════════════════════════════════
  # TOP PANEL: density curves
  # ════════════════════════════════════════════════════════════
  plot(x_grid, d_pp0,
       type = "l",
       main = paste0("Posterior of mu | theta = ", th),
       xlab = "",             # no x label — shared with bottom panel
       ylab = "Density",
       xlim = range(x_grid),
       ylim = c(0, ylim_top),
       col  = model_cols[1], lwd = 2, lty = model_lty[1],
       xaxt = "n")            # suppress x axis — bottom panel has it
  
  lines(x_grid, d_pp05, col = model_cols[2], lwd = 2, lty = model_lty[2])
  lines(x_grid, d_ic,   col = model_cols[3], lwd = 2, lty = model_lty[3])
  lines(d_mpp,           col = model_cols[4], lwd = 2, lty = model_lty[4])
  lines(d_lcpp,          col = model_cols[5], lwd = 2, lty = model_lty[5])
  
  abline(v = th,     col = "black",     lwd = 2)
  abline(v = XBAR_0, col = "darkgreen", lwd = 1, lty = 3)
  
  legend("topright",
         legend = c(model_names,
                    paste("True theta =", th),
                    paste("xbar_0 =", XBAR_0)),
         col  = c(model_cols, "black", "darkgreen"),
         lty  = c(model_lty, 1, 3),
         lwd  = c(rep(2, n_models), 2, 1),
         bty  = "n", cex = 0.7)
  
  # ════════════════════════════════════════════════════════════
  # BOTTOM PANEL: posterior means + 95% CIs (forest plot)
  # ════════════════════════════════════════════════════════════
  par(mar = c(5, 4, 1, 2))   # bottom panel: small top margin, full bottom
  
  # y positions: model 1 at top (y = n_models), model 5 at bottom (y = 1)
  y_pos <- n_models:1
  
  # Empty plot — sets up axes and labels
  plot(x    = range(x_grid),
       y    = c(0.5, n_models + 0.5),
       type = "n",
       xlab = expression(mu),
       ylab = "",
       yaxt = "n",           # suppress default y axis — we draw our own
       xlim = range(x_grid))
  
  # Model name labels on y axis
  axis(side   = 2,
       at     = y_pos,
       labels = model_names,
       las    = 2,           # horizontal labels
       cex.axis = 0.9,
       tick   = FALSE)       # no tick marks, just labels
  
  # Light horizontal grid lines
  abline(h   = y_pos,
         col = "gray90",
         lwd = 1)
  
  # True theta reference line
  abline(v   = th,
         col = "black",
         lwd = 2,
         lty = 2)
  
  # Historical mean reference line
  abline(v   = XBAR_0,
         col = "darkgreen",
         lwd = 1,
         lty = 3)
  
  # Draw CI and mean for each model
  for (j in 1:n_models) {
    y <- y_pos[j]
    
    # CI horizontal line
    lines(c(cis[j, 1], cis[j, 2]),
          c(y, y),
          col = model_cols[j],
          lwd = 2)
    
    # End caps
    segments(cis[j, 1], y - 0.15, cis[j, 1], y + 0.15,
             col = model_cols[j], lwd = 2)
    segments(cis[j, 2], y - 0.15, cis[j, 2], y + 0.15,
             col = model_cols[j], lwd = 2)
    
    # Posterior mean as filled circle
    points(means[j], y,
           pch = 16,
           col = model_cols[j],
           cex = 1.4)
    
    # Annotate mean value to the right
    text(x      = cis[j, 2] + 0.02,
         y      = y,
         labels = round(means[j], 3),
         col    = model_cols[j],
         cex    = 0.75,
         pos    = 4)
  }
  
  # # Bias arrows for MPP and LCPP only - commented out bc makes plot too confusing
  # for (j in 4:5) {   # j=4 MPP, j=5 LCPP
  #   bias_j <- means[j] - th
  #   if (abs(bias_j) > 0.01) {
  #     y_arrow <- y_pos[j] + 0.35
  #     arrows(x0     = th,
  #            x1     = means[j],
  #            y0     = y_arrow,
  #            y1     = y_arrow,
  #            col    = model_cols[j],
  #            lwd    = 1.5,
  #            length = 0.07,
  #            code   = 3)
  #     text(x      = (th + means[j]) / 2,
  #          y      = y_arrow + 0.18,
  #          labels = paste0("bias=", round(bias_j, 3)),
  #          col    = model_cols[j],
  #          cex    = 0.7)
  #   }
  # }
}

# Reset layout to default single panel
layout(1)
par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))


# 4. Discrepancy and tau posterior dist  - not presented in report

par(mfrow = c(2, 3), mar = c(4, 4, 3, 1))

# ── Top row: distribution of discrepancy (xbar - xbar_0) ──────
for (i in 1:3) {
  th  <- theta_scenarios[i]
  sub <- results[round(results$theta_true, 8) == th, ]
  # PP0 posterior mean ≈ xbar under flat prior
  discrepancy <- sub$muhat_PP0 - XBAR_0
  
  hist(discrepancy,
       breaks = 40,
       main   = paste0("Discrepancy | theta=", th,
                       "\nE[xbar-xbar_0]=",
                       round(mean(discrepancy, na.rm = TRUE), 2)),
       xlab   = expression(bar(x) - bar(x)[0]),
       col    = cols[i], border = "white", freq = FALSE)
  abline(v = th - THETA_0, col = "black", lwd = 2)
  abline(v = 0,            col = "red",   lwd = 1, lty = 2)
  legend("topright",
         legend = paste("True drift =", round(th - THETA_0, 1)),
         lwd = 2, bty = "n", cex = 0.8)
}

# ── Bottom row: discrepancy vs log(tau) ────────────────────────
for (i in 1:3) {
  th  <- theta_scenarios[i]
  sub <- results[round(results$theta_true, 8) == th, ]
  discrepancy <- sub$muhat_PP0 - XBAR_0
  
  plot(discrepancy,
       log(sub$tau_hat + 0.001),
       pch  = 16,
       col  = adjustcolor(cols[i], alpha.f = 0.1),
       main = paste0("Discrepancy vs log(tau)\ntheta=", th),
       xlab = expression(bar(x) - bar(x)[0]),
       ylab = expression(log(tau)))
  
  lo       <- loess(log(sub$tau_hat + 0.001) ~ discrepancy)
  disc_seq <- seq(min(discrepancy, na.rm = TRUE),
                  max(discrepancy, na.rm = TRUE),
                  length.out = 100)
  lines(disc_seq, predict(lo, disc_seq), col = "black", lwd = 2)
}


# 5. ci width summary plot - also not presented

ci_width <- do.call(rbind, lapply(theta_scenarios, function(th) {
  sub <- results[round(results$theta_true, 8) == th, ]
  data.frame(
    theta      = th,
    drift      = th - THETA_0,
    width_PP0  = mean(sub$muhat_PP0_q975  - sub$muhat_PP0_q025,  na.rm = TRUE),
    width_PP05 = mean(sub$muhat_PP05_q975 - sub$muhat_PP05_q025, na.rm = TRUE),
    width_IC   = mean(sub$muhat_IC_q975   - sub$muhat_IC_q025,   na.rm = TRUE),
    width_MPP  = mean(sub$muhat_MPP_q975  - sub$muhat_MPP_q025,  na.rm = TRUE),
    width_LCPP = mean(sub$muhat_LCPP_q975 - sub$muhat_LCPP_q025, na.rm = TRUE)
  )
}))

ylim_top <- max(ci_width[, c("width_PP0","width_PP05",
                             "width_IC","width_MPP","width_LCPP")]) * 1.1

par(mfrow = c(1, 1), mar = c(5, 4, 4, 2))
plot(ci_width$drift, ci_width$width_PP0,
     type = "b", pch = 16, col = "gray50", lwd = 2, lty = 2,
     main = "Average posterior CI width by drift scenario",
     xlab = "Drift (theta - theta_0)",
     ylab = "Average CI width",
     ylim = c(0, ylim_top), xaxt = "n")
axis(1, at = c(0, 0.3, 0.6),
     labels = c("0\n(no drift)", "0.3\n(moderate)", "0.6\n(large)"))
lines(ci_width$drift, ci_width$width_PP05,
      type = "b", pch = 16, col = "darkgray", lwd = 2, lty = 2)
lines(ci_width$drift, ci_width$width_IC,
      type = "b", pch = 16, col = "red",      lwd = 2)
lines(ci_width$drift, ci_width$width_MPP,
      type = "b", pch = 16, col = "orange",   lwd = 2)
lines(ci_width$drift, ci_width$width_LCPP,
      type = "b", pch = 16, col = "blue",     lwd = 2)
legend("topleft",
       legend = c("PP(a=0)", "PP(a=0.5)", "IC(a=1)", "MPP", "LCPP"),
       col    = c("gray50", "darkgray", "red", "orange", "blue"),
       lty    = c(2, 2, 1, 1, 1), lwd = 2, pch = 16, bty = "n")


# 6. MCMC diagnostics

# check Rhat, ESS, autocorrelation, divergences etc. 

for (th in theta_scenarios) {
  
  cat("\n=================================================\n")
  cat(" DIAGNOSTICS: theta =", th, "\n")
  cat("=================================================\n\n")
  
  # ── MPP ───────────────────────────────────────────────────────
  cat("--- MPP ---\n")
  fit_m    <- fits_mpp[[as.character(th)]]
  chains_m <- As.mcmc.list(fit_m, pars = c("mu", "alpha_0"))
  
  cat("R-hat (want < 1.05):\n")
  print(gelman.diag(chains_m))
  
  cat("ESS (want > 1000 for CIs):\n")
  print(effectiveSize(chains_m))
  
  cat("Autocorrelation at lags 1, 5, 10, 50:\n")
  print(autocorr.diag(chains_m, lags = c(1, 5, 10, 50)))
  
  cat("Divergences:", get_num_divergent(fit_m), "\n\n")
  
  # ── LCPP ──────────────────────────────────────────────────────
  cat("--- LCPP ---\n")
  fit_l    <- fits_lcpp[[as.character(th)]]
  chains_l <- As.mcmc.list(fit_l, pars = c("mu", "alpha_0", "log_tau"))
  
  cat("R-hat:\n")
  print(gelman.diag(chains_l))
  
  cat("ESS:\n")
  print(effectiveSize(chains_l))
  
  cat("Autocorrelation:\n")
  print(autocorr.diag(chains_l, lags = c(1, 5, 10, 50)))
  
  cat("Divergences:", get_num_divergent(fit_l), "\n")
  check_hmc_diagnostics(fit_l)
}


# MCMC Trace plots 

for (th in theta_scenarios) {
  
  # MPP — 1 row x 2 panels
  par(mfrow = c(1, 2), mar = c(4, 4, 4, 1), oma = c(0, 0, 3, 0))
  fit_m    <- fits_mpp[[as.character(th)]]
  chains_m <- As.mcmc.list(fit_m, pars = c("mu", "alpha_0"))
  
  param_labels_mpp <- c(mu      = expression(mu),
                        alpha_0 = expression(alpha[0]))
  
  for (param in c("mu", "alpha_0")) {
    param_mat <- do.call(cbind,
                         lapply(chains_m, function(ch) ch[, param]))
    matplot(param_mat,
            type = "l", lty = 1,
            col  = c("blue", "red", "green3", "purple"),
            main = "", xlab = "Iteration", ylab = "")
    title(main = param_labels_mpp[[param]], cex.main = 1.4)
  }
  mtext(paste0("MPP Trace Plots | theta = ", th),
        outer = TRUE, cex = 1.3, font = 2, line = 1)
  
  # LCPP — 1 row x 3 panels
  par(mfrow = c(1, 3), mar = c(4, 4, 4, 1), oma = c(0, 0, 3, 0))
  fit_l    <- fits_lcpp[[as.character(th)]]
  chains_l <- As.mcmc.list(fit_l, pars = c("mu", "alpha_0", "log_tau"))
  
  param_labels_lcpp <- c(mu      = expression(mu),
                         alpha_0 = expression(alpha[0]),
                         log_tau = expression(log(tau)))
  
  for (param in c("mu", "alpha_0", "log_tau")) {
    param_mat <- do.call(cbind,
                         lapply(chains_l, function(ch) ch[, param]))
    matplot(param_mat,
            type = "l", lty = 1,
            col  = c("blue", "red", "green3", "purple"),
            main = "", xlab = "Iteration", ylab = "")
    title(main = param_labels_lcpp[[param]], cex.main = 1.4)
  }
  mtext(paste0("LCPP Trace Plots | theta = ", th),
        outer = TRUE, cex = 1.3, font = 2, line = 1)
}


# MCMC ACF plots

for (th in theta_scenarios) {
  
  # ── MPP: 1 x 2 ───────────────────────────────────────────────
  par(mfrow = c(1, 2), mar = c(5, 5, 5, 2), oma = c(0, 0, 4, 0))
  fit_m    <- fits_mpp[[as.character(th)]]
  chains_m <- As.mcmc.list(fit_m, pars = c("mu", "alpha_0"))
  
  param_labels_mpp <- c(mu      = expression(mu),
                        alpha_0 = expression(alpha[0]))
  
  for (param in c("mu", "alpha_0")) {
    all_draws <- unlist(lapply(chains_m, function(ch) ch[, param]))
    acf(all_draws,
        lag.max  = 50,
        main     = "",
        xlab     = "Lag",
        ylab     = "Autocorrelation",
        col      = "orange", lwd = 2,
        ci.col   = "gray40",
        cex.lab  = 1.2, cex.axis = 1.1)
    title(main = param_labels_mpp[[param]], cex.main = 1.5)
    abline(h = 0, col = "black", lwd = 1)
  }
  mtext(paste0("MPP Autocorrelation | theta = ", th),
        outer = TRUE, cex = 1.4, font = 2, line = 1)
  
  # ── LCPP: 1 x 3 ──────────────────────────────────────────────
  par(mfrow = c(1, 3), mar = c(5, 5, 5, 2), oma = c(0, 0, 4, 0))
  fit_l    <- fits_lcpp[[as.character(th)]]
  chains_l <- As.mcmc.list(fit_l, pars = c("mu", "alpha_0", "log_tau"))
  
  param_labels_lcpp <- c(mu      = expression(mu),
                         alpha_0 = expression(alpha[0]),
                         log_tau = expression(log(tau)))
  
  for (param in c("mu", "alpha_0", "log_tau")) {
    all_draws <- unlist(lapply(chains_l, function(ch) ch[, param]))
    acf(all_draws,
        lag.max  = 50,
        main     = "",
        xlab     = "Lag",
        ylab     = "Autocorrelation",
        col      = "blue", lwd = 2,
        ci.col   = "gray40",
        cex.lab  = 1.2, cex.axis = 1.1)
    title(main = param_labels_lcpp[[param]], cex.main = 1.5)
    abline(h = 0, col = "black", lwd = 1)
  }
  mtext(paste0("LCPP Autocorrelation | theta = ", th),
        outer = TRUE, cex = 1.4, font = 2, line = 1)
}

