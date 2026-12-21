use std::fmt::Display;
use ndarray::{Array1, Array2};
use nalgebra::DMatrix;
#[cfg(feature = "serde")]
use serde::{Serialize, Deserialize};
use crate::error::{DigiFiError, ErrorTitle};
use crate::utilities::{
    LARGE_TEXT_BREAK, SMALL_TEXT_BREAK, MatrixConversion, FeatureCollection,
    loss_functions::{LossFunction, SSE},
};
use crate::statistics::{
    self, stat_tests, ProbabilityDistribution,
    continuous_distributions::StudentsTDistribution,
};


#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// The resul of the linear regression function.
pub struct SimpleLinearRegressionResult {
    /// Trained values of the linear regression model (in the same order as the features that were input into the model)
    pub all_coefficients: Array1<f64>,
    /// `X^{T}X`
    pub  x_t_x: Array2<f64>,
    /// `(X^{T}X)^{-1}`
    pub  x_t_x_inv: Array2<f64>,
}

impl Display for SimpleLinearRegressionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result: String = LARGE_TEXT_BREAK.to_owned()
            + "Simple Linear Regression Result\n"
            + LARGE_TEXT_BREAK
            + &format!("Coefficients: {}\n", self.all_coefficients)
            + LARGE_TEXT_BREAK
            + &format!("X^T X: {}\n", self.x_t_x)
            + &format!("inv(X^T X): {}\n", self.x_t_x_inv)
            + LARGE_TEXT_BREAK;
        write!(f, "{}", result)
    }
}


/// Statistical model that estimates the linear dependency between a scalar response and one or more explanatory variables.
/// 
/// # Input
/// - `x`: Matrix of explanatory variables, where each matrix column corresponds to one variable.
/// - `y`: Observed response values
/// 
/// # Output
/// - Parameters of the linear regression model
/// 
/// # Errors
/// - Returns an error if the length of matrix `x` does not match the length of vector `y`.
/// 
/// # LaTeX Formula
/// - y = X\\cdot\\beta
/// 
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Linear_regression>
/// - Original Source: N/A
///
/// # Examples
///
/// ```rust
/// use ndarray::{Array1, Array2, array};
/// use digifi::utilities::TEST_ACCURACY;
/// use digifi::statistics::linear_regression;
///
/// let y: Array1<f64> = array![1.0, 2.0, 3.0];
/// let x: Array2<f64> = array![[1.0, 3.0, 1.0], [4.0, 4.0, 1.0], [6.0, 5.0, 1.0]];
/// let params: Array1<f64> = linear_regression(&x, &y).unwrap().all_coefficients;
///
/// // The results were found using LinearRegression from sklearn
/// let results: Array1<f64> = Array1::from(vec![-2.49556592e-16, 1.0, -2.0]);
/// assert!((&params - &results).map(|v| v.abs() ).sum() < TEST_ACCURACY);
/// ```
pub fn linear_regression(x: &Array2<f64>, y: &Array1<f64>) -> Result<SimpleLinearRegressionResult, DigiFiError> {
    if x.dim().0 != y.len() {
        return Err(DigiFiError::UnmatchingLength { array_1: "x".to_owned(), array_2: "y".to_owned(), });
    }
    let square_matrix: Array2<f64> = x.t().dot(x);
    // Matrix inverse is done via nalgebra.
    let n_square_matrix: DMatrix<f64> = MatrixConversion::ndarray_to_nalgebra(&square_matrix);
    let n_inv_matrix: DMatrix<f64> = n_square_matrix.try_inverse()
        .ok_or(DigiFiError::Other { title: "Linear Regression".to_owned(), details: "No matrix inverse exists to perform linear regression.".to_owned(), })?;
    let inv_matrix: Array2<f64> = MatrixConversion::nalgebra_to_ndarray(n_inv_matrix)?;
    let all_coefficients: Array1<f64> = inv_matrix.dot(&x.t().dot(&y.t()));
    Ok(SimpleLinearRegressionResult { all_coefficients, x_t_x: square_matrix, x_t_x_inv: inv_matrix, })
}


#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LinearRegressionInterceptResult {
    /// Intercept of the linear regression model
    pub intercept: Option<f64>,
    /// Standard error of the intercept (i.e., uncertainty in the estimate of the coefficient)
    pub standard_error: Option<f64>,
    /// Null hypothesis for coefficient of the feature in the linear regression model
    pub t_test_h0: Option<f64>,
    /// T-test result
    pub t_test_reject_h0: Option<bool>,
    /// t-statistic of the t-test
    pub t_test_t_score: Option<f64>,
    /// Degrees of freedom used in the t-test
    pub t_test_dof: Option<f64>,
    /// p-value of the t-test
    pub t_test_p_value: Option<f64>,
    /// Confidence level of the t-test
    pub t_test_cl: Option<f64>
}

impl Display for LinearRegressionInterceptResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result: String = String::from("\tIntercept\n")
            + &format!("\tCoefficient: {}\n", self.intercept.unwrap_or(f64::NAN))
            + &format!("\tStandard Error (Intercept): {}\n", self.standard_error.unwrap_or(f64::NAN))
            + SMALL_TEXT_BREAK
            + &format!("\tt-Test Degrees of Freedom: {}\n", self.t_test_dof.unwrap_or(f64::NAN))
            + &format!("\tt-Test Null Hypothesis: {}\n", self.t_test_h0.unwrap_or(f64::NAN))
            + &format!("\tt-Test Reject Null Hypothesis: {}\n", match self.t_test_reject_h0 { Some(b) => b.to_string(), None => "".to_owned(), })
            + &format!("\tt-statistic: {}\n", self.t_test_t_score.unwrap_or(f64::NAN))
            + &format!("\tp-value: {}\n", self.t_test_p_value.unwrap_or(f64::NAN))
            + &format!("\tConfidence Level: {}\n", self.t_test_cl.unwrap_or(f64::NAN));
        write!(f, "{}", result)
    }
}


#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// The data relevant to the specific linear regression feature.
pub struct LinearRegressionFeatureResult {
    /// Optional name of the coefficient or associated feature
    pub coefficient_name: Option<String>,
    /// Value of the coefficient
    pub coefficient: f64,
    /// Standard error of the feature (i.e., uncertainty in the estimate of the coefficient)
    pub standard_error: Option<f64>,
    /// Covariance of the feature (i.e., `Xi`) against the model's dependent variable (i.e., `Y`)
    pub covariance: Option<f64>,
    /// Pearson correlation of the feature (i.e., `Xi`) agains the model's dependent variable (i.e., `Y`)
    pub pearson_correlation: Option<f64>,
    /// Null hypothesis for coefficient of the feature in the linear regression model
    pub t_test_h0: Option<f64>,
    /// T-test result
    pub t_test_reject_h0: Option<bool>,
    /// t-statistic of the t-test
    pub t_test_t_score: Option<f64>,
    /// Degrees of freedom used in the t-test
    pub t_test_dof: Option<f64>,
    /// p-value of the t-test
    pub t_test_p_value: Option<f64>,
    /// Confidence level of the t-test
    pub t_test_cl: Option<f64>,
    /// F-test result
    pub f_test_reject_h0: Option<bool>,
    /// F-statistic of the F-test
    pub f_test_f_score: Option<f64>,
    /// Number of groups
    pub f_test_k: Option<f64>,
    /// Total data size (Total number of data points in all groups)
    pub f_test_n: Option<f64>,
    /// Overall mean of the data
    pub f_test_overall_mean: Option<f64>,
    /// Explained variance (Between-group variability)
    pub f_test_explained_variance: Option<f64>,
    /// Unexplained variance (Within-group variability)
    pub f_test_unexplained_variance: Option<f64>,
    /// Numerator degrees of freedom used in the F-test (i.e., `k-1`)
    pub f_test_dof_1: Option<f64>,
    /// Denominator degrees of freedom used in the F-test (i.e., `n-k`)
    pub f_test_dof_2: Option<f64>,
    /// p-value of the F-test
    pub f_test_p_value: Option<f64>,
    /// Confidence level of the F-test
    pub f_test_cl: Option<f64>,
    /// Cointegration test between the feature (i.e., `Xi`) anf the model's dependent variable (i.e., `Y`)
    pub cointegrated: Option<bool>,
    /// Confidence level of the cointegration test
    pub cointegration_cl: Option<f64>,
    /// Variance inflation factor
    pub vif: Option<f64>,
}

impl Display for LinearRegressionFeatureResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result: String = format!("\tCoefficient {}\n", match &self.coefficient_name { Some(v) => v.to_string(), None => "".to_owned(), })
            + &format!("\tCoefficient: {}\n", self.coefficient)
            + &format!("\tStandard Error (Coefficient): {}\n", self.standard_error.unwrap_or(f64::NAN))
            + &format!("\tCovariance: {}\n", self.covariance.unwrap_or(f64::NAN))
            + &format!("\tPearson Correlation: {}\n", self.pearson_correlation.unwrap_or(f64::NAN))
            + &format!("\tVariance Inflation Factor: {}\n", self.vif.unwrap_or(f64::NAN))
            + SMALL_TEXT_BREAK
            + &format!("\tt-Test Degrees of Freedom: {}\n", self.t_test_dof.unwrap_or(f64::NAN))
            + &format!("\tt-Test Null Hypothesis: {}\n", self.t_test_h0.unwrap_or(f64::NAN))
            + &format!("\tt-Test Reject Null Hypothesis: {}\n", match self.t_test_reject_h0 { Some(b) => b.to_string(), None => "".to_owned(), })
            + &format!("\tt-statistic: {}\n", self.t_test_t_score.unwrap_or(f64::NAN))
            + &format!("\tp-value: {}\n", self.t_test_p_value.unwrap_or(f64::NAN))
            + &format!("\tConfidence Level: {}\n", self.t_test_cl.unwrap_or(f64::NAN))
            + SMALL_TEXT_BREAK
            + &format!("\tF-Test Number of Groups: {}\n", self.f_test_k.unwrap_or(f64::NAN))
            + &format!("\tF-Test Total Data Size: {}\n", self.f_test_n.unwrap_or(f64::NAN))
            + &format!("\tF-Test Overall Mean: {}\n", self.f_test_overall_mean.unwrap_or(f64::NAN))
            + &format!("\tF-Test Explained Variance: {}\n", self.f_test_explained_variance.unwrap_or(f64::NAN))
            + &format!("\tF-Test Unexplained Variance: {}\n", self.f_test_unexplained_variance.unwrap_or(f64::NAN))
            + &format!("\tF-Test Numerator Degrees of Freedom (d_1): {}\n", self.f_test_dof_1.unwrap_or(f64::NAN))
            + &format!("\tF-Test Denominator Degrees of Freedom (d_2): {}\n", self.f_test_dof_2.unwrap_or(f64::NAN))
            + &format!("\tF-Test Reject Null Hypothesis: {}\n", match self.f_test_reject_h0 { Some(b) => b.to_string(), None => "".to_owned(), })
            + &format!("\tF-statistic: {}\n", self.f_test_f_score.unwrap_or(f64::NAN))
            + &format!("\tp-value: {}\n", self.f_test_p_value.unwrap_or(f64::NAN))
            + &format!("\tConfidence Level: {}\n", self.f_test_cl.unwrap_or(f64::NAN))
            + SMALL_TEXT_BREAK
            + &format!("\tCointegrated: {}\n", match self.cointegrated { Some(b) => b.to_string(), None => "".to_owned(), })
            + &format!("\tConfidence Level: {}\n", self.cointegration_cl.unwrap_or(f64::NAN));
        write!(f, "{}", result)
    }
}


#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// The data resulting from linear regression analysis.
pub struct LinearRegressionResult {
    /// Trained values of the linear regression model (in the same order as the features that were input into the model)
    pub all_coefficients: Array1<f64>,
    /// Intercept of the linear regression model and its metadata
    pub intercept: LinearRegressionInterceptResult,
    /// Coefficients of the linear regression model and their metadata
    pub coefficients: Vec<LinearRegressionFeatureResult>,
    /// Delta degrees of freedom of the linear regression model (i.e., degrees of freedom = N - ddof)
    pub ddof: usize,
    /// Residual sum of squares (sum of squared residuals (i.e., SSR) or the sum of squared estimate of errors (i.e., SSE))
    pub sse: Option<f64>,
    /// Standard error of the regression
    pub se: Option<f64>,
    /// Coefficient of determination, the ratio of exaplained variance to all variance
    pub r_squared: Option<f64>,
    /// Adjusted R-squared for the upward bias in the R-squared due to estimated values of the parameters used
    pub adjusted_r_squared: Option<f64>,
    /// Maximised likelihood of the model
    pub max_likelihood: Option<f64>,
    /// Maximised log-likelihood of the model
    pub max_log_likelihood: Option<f64>,
}

impl Display for LinearRegressionResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result: String = LARGE_TEXT_BREAK.to_owned()
            + "Linear Regression Analysis Result\n"
            + LARGE_TEXT_BREAK
            + &self.intercept.to_string()
            + LARGE_TEXT_BREAK
            + &self.coefficients.iter().map(|f| f.to_string() ).collect::<Vec<String>>().join(LARGE_TEXT_BREAK)
            + LARGE_TEXT_BREAK
            + &format!("Delta Degrees of Freedom: {}\n", self.ddof)
            + &format!("Sum of Squared Estimate of Errors: {}\n", self.sse.unwrap_or(f64::NAN))
            + &format!("Standard Error (Regression): {}\n", self.se.unwrap_or(f64::NAN))
            + &format!("Coefficient of Determination (R-Squared): {}\n", self.r_squared.unwrap_or(f64::NAN))
            + &format!("Adjusted Coefficient of Determination (Adjusted R-Squared): {}\n", self.adjusted_r_squared.unwrap_or(f64::NAN))
            + &format!("Maximised Likelihood: {}\n", self.max_likelihood.unwrap_or(f64::NAN))
            + &format!("Maximised Log Likelihood: {}\n", self.max_log_likelihood.unwrap_or(f64::NAN))
            + LARGE_TEXT_BREAK;
        write!(f, "{}", result)
    }
}


#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Settings of the linear regression analysis.
pub struct LinearRegressionSettings {
    /// Whether to compute a residual sum of squares
    pub enable_sse: bool,
    /// Whether to compute standard error of the regression
    pub enable_se: bool,
    /// Whether to compute R-squared
    pub enable_r_squared: bool,
    /// Whether to compute adjusted R-squared
    pub enable_adjusted_r_squared: bool,
    /// Whether to compute maximised likelihood and log-likelihood of the model
    pub enable_max_likelihood: bool,
    /// Whether to compute standard error for each coefficient
    pub enable_se_coef: bool,
    /// Whether to compute covariance for each feature
    pub enable_cov: bool,
    /// Whether to compute Pearson correlation for each feature
    pub enable_pearson_corr: bool,
    /// Whether to run t-test for each coefficient
    pub enable_t_test: bool,
    /// Confidence level for the t-test
    pub t_test_cl: Option<stat_tests::ConfidenceLevel>,
    /// Null hypotheses for the t-test (the last value is the null hypothesis for the intercept)
    pub t_test_h0s: Option<Vec<f64>>,
    /// Whether to run oneway F-test for each feature
    pub enable_f_test: bool,
    /// Confidence level for the F-test
    pub f_test_cl: Option<stat_tests::ConfidenceLevel>,
    /// Whether to run cointegration test for each feature
    pub enable_cointegration: bool,
    /// Confidence level for the cointegration test 
    pub cointegration_cl: Option<stat_tests::ConfidenceLevel>,
    /// Whether to compute VIF for each feature
    pub enable_vif: bool,
}

impl LinearRegressionSettings {
    /// Returns linear regression settings with all settings enabled.
    /// 
    /// Note: This is a short cut to construct the settings for the full linear regression analysis.
    pub fn enable_all() -> Self {
        Self {
            enable_sse: true, enable_se: true, enable_r_squared: true, enable_adjusted_r_squared: true, enable_max_likelihood: true,
            enable_se_coef: true, enable_cov: true, enable_pearson_corr: true,
            enable_t_test: true, t_test_cl: Some(stat_tests::ConfidenceLevel::default()), t_test_h0s: None,
            enable_f_test: true, f_test_cl: Some(stat_tests::ConfidenceLevel::default()),
            enable_cointegration: true, cointegration_cl: Some(stat_tests::ConfidenceLevel::default()),
            enable_vif: true,
        }
    }

    /// Returns linear regression settings with all settings disabled.
    /// 
    /// Note: This is a short cut to construct the settings for the minimalistic linear regression analysis.
    pub fn disable_all() -> Self {
        Self {
            enable_sse: false, enable_se: false, enable_r_squared: false, enable_adjusted_r_squared: false, enable_max_likelihood: false,
            enable_se_coef: false, enable_cov: false, enable_pearson_corr: false,
            enable_t_test: false, t_test_cl: None, t_test_h0s: None,
            enable_f_test: false, f_test_cl: None,
            enable_cointegration: false, cointegration_cl: None,
            enable_vif: false,
        }
    }
}

impl Display for LinearRegressionSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let result: String = LARGE_TEXT_BREAK.to_owned()
            + "Linear Regression Settings\n"
            + LARGE_TEXT_BREAK
            + &format!("Enable SSE: {}\n", self.enable_sse)
            + &format!("Enable SE (Regression): {}\n", self.enable_se)
            + &format!("Enable Coefficient of Determination: {}\n", self.enable_r_squared)
            + &format!("Enable Adjusted Coefficient of Determination: {}\n", self.enable_adjusted_r_squared)
            + &format!("Enable Maximum Likelihood: {}\n", self.enable_max_likelihood)
            + &format!("Enable SE (Coefficients): {}\n", self.enable_se_coef)
            + &format!("Enable Covariance: {}\n", self.enable_cov)
            + &format!("Enable Pearson Correlation: {}\n", self.enable_pearson_corr)
            + &format!("Enable t-Test: {}\n", self.enable_t_test)
            + &format!("t-Test Confidence Level: {}\n", self.t_test_cl.unwrap_or_default())
            + "t-Test Null Hypotheses: " + &(match &self.t_test_h0s {
                Some(v) => {
                    v.iter().map(|v| v.to_string() ).collect::<Vec<String>>().join(", ")
                },
                None => "".to_owned(),
            }) + "\n"
            + &format!("Enable F-Test: {}\n", self.enable_f_test)
            + &format!("F-Test Confidence Level: {}\n", self.f_test_cl.unwrap_or_default())
            + &format!("Enable Cointegration: {}\n", self.enable_cointegration)
            + &format!("Cointegration Confidence Level: {}\n", self.cointegration_cl.unwrap_or_default())
            + &format!("Enable Variance Inflation Factor: {}\n", self.enable_vif)
            + LARGE_TEXT_BREAK;
        write!(f, "{}", result)
    }
}


#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Set of tools for constructing a linear regression model and performing a further analysis of it.
/// 
/// Note: This tool combines other functions and methods from a library under one implementation that is easy to set-up and work with.
/// 
/// # Examples
/// 
/// ```rust
/// use ndarray::Array1;
/// use digifi::utilities::{TEST_ACCURACY, FeatureCollection};
/// use digifi::statistics::{LinearRegressionResult, LinearRegressionSettings, LinearRegressionAnalysis};
///
/// #[cfg(feature = "sample_data")]
/// fn test_t_test_two_sample() -> () {
///     use digifi::utilities::SampleData;
///     
///     // Sample data
///     let sample: SampleData = SampleData::CAPM; 
///     let (_, mut sample_data) = sample.load_sample_data();
///     let market_premium: Array1<f64> = sample_data.remove("Market").unwrap() - sample_data.remove("RF").unwrap();
///     let mut fc: FeatureCollection = FeatureCollection::new();
///     fc.add_constant = true;
///     fc.add_feature(market_premium.into_iter(), "Market Premium").unwrap();
///     fc.add_feature(sample_data.remove("SMB").unwrap().into_iter(), "SMB").unwrap();
///     fc.add_feature(sample_data.remove("HML").unwrap().into_iter(), "HML").unwrap();
///     fc.add_feature(sample_data.remove("RMW").unwrap().into_iter(), "RMW").unwrap();
///     fc.add_feature(sample_data.remove("CMA").unwrap().into_iter(), "CMA").unwrap();
///     let risk_premium: Array1<f64> = sample_data.remove("Stock Returns").unwrap();
/// 
///     // Linear regression analysis
///     let lra: LinearRegressionAnalysis = LinearRegressionAnalysis::new(LinearRegressionSettings::enable_all());
///     let lr_result: LinearRegressionResult = lra.run(&mut fc, &risk_premium).unwrap();
/// 
///     // The results were found using LinearRegression from sklearn
///     assert!((lr_result.intercept.intercept.unwrap() - 0.01353015).abs() < TEST_ACCURACY);
///     assert!((lr_result.coefficients[0].coefficient - 1.37731033).abs() < TEST_ACCURACY);
///     assert!((lr_result.coefficients[1].coefficient - -0.38490771).abs() < TEST_ACCURACY);
///     assert!((lr_result.coefficients[2].coefficient - -0.58771487).abs() < TEST_ACCURACY);
///     assert!((lr_result.coefficients[3].coefficient - 0.11692186).abs() < TEST_ACCURACY);
///     assert!((lr_result.coefficients[4].coefficient - 0.4192746).abs() < TEST_ACCURACY);
/// }
/// ```
pub struct LinearRegressionAnalysis {
    /// Linear regression analysis settings
    pub settings: LinearRegressionSettings,
}

impl LinearRegressionAnalysis {
    /// Constructs a new instance of `LinearRegressionAnalysis`.
    /// 
    /// # Input
    /// - `settings`: Settings of the linear regression analysis (these determine what analysis and tests will be computed)
    pub fn new(settings: LinearRegressionSettings) -> Self {
        Self { settings, }
    }

    /// Validates the input data for the linear regression analysis.
    fn validate_input(&self, fc: &FeatureCollection, y: &Array1<f64>) -> Result<(), DigiFiError> {
        let y_len: usize = y.len();
        // Input validation
        if y.is_empty() {
            return Err(DigiFiError::ValidationError { title: Self::error_title(), details: "Array `y` must not be empty.".to_owned() ,});
        }
        match fc.feature_size() {
            Some(feature_len) => {
                if  feature_len != y_len {
                    return Err(DigiFiError::UnmatchingLength { array_1: "feature".to_owned(), array_2: "y".to_owned(), });
                }
            },
            None => {
                return Err(DigiFiError::ValidationError { title: Self::error_title(), details: "The feature collection is empty.".to_owned(), });
            },
        }
        if y_len < fc.ddof() {
            return Err(DigiFiError::Other { title: Self::error_title(), details: "There are fewer data points in `y` array than `ddof`.".to_owned() });
        }
        if self.settings.enable_t_test {
            if let Some(v) = &self.settings.t_test_h0s {
                if v.len() != fc.ddof() {
                    return Err(DigiFiError::UnmatchingLength { array_1: "feature collection's DDoF".to_owned(), array_2: "t_test_h0s".to_owned(), });
                }
            }
        }
        Ok(())
    }

    /// Runs linear regression model along with the configured tests.
    /// 
    /// # Input
    /// - `fc`: Feature collection with features of the model (i.e., collection of series that represent different features)
    /// - `y`: Observed response values
    /// 
    /// # Errors
    /// - Returns an error if the length of any of the features `Xi` does not match the length of vector `Y`.
    pub fn run(&self, fc: &FeatureCollection, y: &Array1<f64>) -> Result<LinearRegressionResult, DigiFiError> {
        self.validate_input(fc, y)?;
        let y_len: usize = y.len();
        let fc_len: usize = fc.len();
        // Linear regression model
        let x_matrix: Array2<f64> = fc.get_matrix()?;
        let slr_result: SimpleLinearRegressionResult = linear_regression(&x_matrix, y)?;
        // let all_coefficients: Array1<f64> = statistics::linear_regression(&x_matrix, y)?;
        let y_prediction: Array1<f64> = x_matrix.dot(&slr_result.all_coefficients);
        // Conjoined statistics
        let ddof: usize = fc.ddof();
        let mut coefficients: Vec<LinearRegressionFeatureResult> = vec![];
        for i in 0..fc_len {
            let x: &Array1<f64> = &fc.features[i];
            let mut coefficient: LinearRegressionFeatureResult = LinearRegressionFeatureResult::default();
            coefficient.coefficient_name = Some(fc.feature_names[i].clone());
            coefficient.coefficient = slr_result.all_coefficients[i];
            if self.settings.enable_se_coef { coefficient.standard_error = Some(statistics::se_lr_coefficient(y, &y_prediction, x, ddof)?); }
            if self.settings.enable_cov { coefficient.covariance = Some(statistics::covariance(y, x, 0)?); }
            if self.settings.enable_pearson_corr { coefficient.pearson_correlation = Some(statistics::pearson_correlation(y, x, 1)?); }
            if self.settings.enable_t_test {
                let beta_0: Option<f64> = match &self.settings.t_test_h0s { Some(v) => Some(v[i]), None => None, };
                let t_test_result: stat_tests::TTestResult = stat_tests::t_test_lr(coefficient.coefficient, beta_0, y, &y_prediction, x, ddof, self.settings.t_test_cl)?;
                coefficient.t_test_h0 = beta_0;
                coefficient.t_test_reject_h0 = Some(t_test_result.reject_h0);
                coefficient.t_test_t_score = Some(t_test_result.t_score);
                coefficient.t_test_dof = Some(t_test_result.dof);
                coefficient.t_test_p_value = Some(t_test_result.p_value);
                coefficient.t_test_cl = Some(t_test_result.p_cl);
            }
            if self.settings.enable_f_test {
                let f_test_result: stat_tests::FTestResult = stat_tests::f_test_anova(vec![y, x], self.settings.f_test_cl)?;
                coefficient.f_test_reject_h0 = Some(f_test_result.reject_h0);
                coefficient.f_test_f_score = Some(f_test_result.f_score);
                coefficient.f_test_k = Some(f_test_result.k);
                coefficient.f_test_n = Some(f_test_result.n);
                coefficient.f_test_overall_mean = Some(f_test_result.overall_mean);
                coefficient.f_test_explained_variance = Some(f_test_result.explained_variance);
                coefficient.f_test_unexplained_variance = Some(f_test_result.unexplained_variance);
                coefficient.f_test_dof_1 = Some(f_test_result.dof_1);
                coefficient.f_test_dof_2 = Some(f_test_result.dof_2);
                coefficient.f_test_p_value = Some(f_test_result.p_value);
                coefficient.f_test_cl = Some(f_test_result.p_cl);
            }
            if self.settings.enable_cointegration {
                let result: stat_tests::CointegrationResult = stat_tests::cointegration(x, y, self.settings.cointegration_cl)?;
                coefficient.cointegrated = Some(result.cointegrated);
                coefficient.cointegration_cl = self.settings.cointegration_cl.clone().map(|v| v.get_p() );
            }
            if self.settings.enable_vif {
                let mut xis: FeatureCollection = fc.features.iter().zip(fc.feature_names.iter()).enumerate()
                    .filter(|(index, _)| index != &i )
                    .fold(FeatureCollection::new(), |mut fc_, (_, (array, label))| {
                        // Note: Safe unwrap since all arrays are in the same original collection
                        fc_.add_feature(array.iter(), label).unwrap();
                        fc_
                    } );
                coefficient.vif = statistics::variance_inflation_factor(&mut xis, x)?;

            }
            coefficients.push(coefficient);
        }
        // Global variables (Variables that will be reused for multiple statistics)
        let sse_: f64 = SSE.loss_iter(y.iter(), y_prediction.iter())?;
        let se_: f64 = (sse_ / (y_len - ddof) as f64).sqrt();
        let intercept_se_: f64 = se_.powi(2) * slr_result.x_t_x_inv[[ddof - 1, ddof - 1]];
        // Interceept
        let mut intercept: LinearRegressionInterceptResult = LinearRegressionInterceptResult::default();
        intercept.intercept = if fc.add_constant { slr_result.all_coefficients.last().copied() } else { None };
        intercept.standard_error = if self.settings.enable_se_coef { Some(intercept_se_) } else { None };
        if let Some(i) = intercept.intercept {
            if self.settings.enable_t_test {
                let h0: f64 = self.settings.t_test_h0s.as_ref().map_or(0.0, |v| *v.iter().last().unwrap_or(&0.0));
                let t_score: f64 = (i - h0) / intercept_se_;
                let dof: f64 = (y_len - ddof) as f64;
                let p_value: f64 = StudentsTDistribution::build(dof)?.cdf(t_score)?;
                let p_cl: f64 = self.settings.t_test_cl.unwrap_or_default().get_p();
                let reject_h0: bool = if p_value < p_cl { true } else { false };
                intercept.t_test_h0 = Some(h0);
                intercept.t_test_t_score = Some(t_score);
                intercept.t_test_dof = Some(dof);
                intercept.t_test_p_value = Some(p_value);
                intercept.t_test_cl = Some(p_cl);
                intercept.t_test_reject_h0 = Some(reject_h0);
            }
        }
        // Global statistics
        let sse: Option<f64> = if self.settings.enable_sse { Some(sse_) } else { None };
        let se: Option<f64> = if self.settings.enable_se { Some(se_) } else { None };
        let r_squared: Option<f64> = if self.settings.enable_r_squared { Some(statistics::r_squared(y, &y_prediction)?) } else { None };
        let adjusted_r_squared: Option<f64> = if self.settings.enable_adjusted_r_squared { Some(statistics::adjusted_r_squared(y, &y_prediction, y_len, fc_len)?) } else { None };
        let max_log_likelihood: Option<f64> = if self.settings.enable_max_likelihood {
            // Sigma is standard deviation of error terms (i.e., epsilon)
            let two_sigma_square: f64 = 2.0 * (y - y_prediction).std(0.0).powi(2);
            Some((y_len as f64) * (1.0 / (two_sigma_square * std::f64::consts::PI).sqrt()).ln() - sse_ / (two_sigma_square))
        } else {
            None
        };
        let max_likelihood: Option<f64> = match max_log_likelihood { Some(l) => Some(l.exp()), None => None, };
        Ok(LinearRegressionResult {
            all_coefficients: slr_result.all_coefficients,
            intercept, coefficients,
            ddof, sse, se, r_squared, adjusted_r_squared, max_likelihood, max_log_likelihood,
        })
    }
}

impl ErrorTitle for LinearRegressionAnalysis {
    fn error_title() -> String {
        String::from("Linear Regression Analysis")
    }
}

impl Display for LinearRegressionAnalysis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.settings.to_string())
    }
}


#[cfg(all(test, feature = "sample_data"))]
mod tests {
    use ndarray::{array, Array1, Array2};
    use crate::utilities::{TEST_ACCURACY, FeatureCollection, sample_data::SampleData};
    use crate::statistics::{linear_regression, LinearRegressionResult, LinearRegressionSettings, LinearRegressionAnalysis};

    #[test]
    fn unit_test_linear_regression() -> () {
        let y: Array1<f64> = array![1.0, 2.0, 3.0];
        let x: Array2<f64> = array![[1.0, 3.0, 1.0], [4.0, 4.0, 1.0], [6.0, 5.0, 1.0]];
        let params: Array1<f64> = linear_regression(&x, &y).unwrap().all_coefficients;
        // The results were found using LinearRegression from sklearn
        let results: Array1<f64> = Array1::from(vec![-2.49556592e-16, 1.0, -2.0]);
        assert!((&params - &results).map(|v| v.abs() ).sum() < TEST_ACCURACY);
    }

    #[test]
    fn unit_test_linear_regression_analysis() -> () {
        // Sample data
        let sample: SampleData = SampleData::CAPM; 
        let (_, mut sample_data) = sample.load_sample_data();
        let market_premium: Array1<f64> = sample_data.remove("Market").unwrap() - sample_data.remove("RF").unwrap();
        let mut fc: FeatureCollection = FeatureCollection::new();
        fc.add_constant = true;
        fc.add_feature(market_premium.into_iter(), "Market Premium").unwrap();
        fc.add_feature(sample_data.remove("SMB").unwrap().into_iter(), "SMB").unwrap();
        fc.add_feature(sample_data.remove("HML").unwrap().into_iter(), "HML").unwrap();
        fc.add_feature(sample_data.remove("RMW").unwrap().into_iter(), "RMW").unwrap();
        fc.add_feature(sample_data.remove("CMA").unwrap().into_iter(), "CMA").unwrap();
        let risk_premium: Array1<f64> = sample_data.remove("Stock Returns").unwrap();
        // Linear regression analysis
        let lra: LinearRegressionAnalysis = LinearRegressionAnalysis::new(LinearRegressionSettings::enable_all());
        let lr_result: LinearRegressionResult = lra.run(&mut fc, &risk_premium).unwrap();
        // The results were found using LinearRegression from sklearn
        assert!((lr_result.intercept.intercept.unwrap() - 0.01353015).abs() < TEST_ACCURACY);
        assert!((lr_result.coefficients[0].coefficient - 1.37731033).abs() < TEST_ACCURACY);
        assert!((lr_result.coefficients[1].coefficient - -0.38490771).abs() < TEST_ACCURACY);
        assert!((lr_result.coefficients[2].coefficient - -0.58771487).abs() < TEST_ACCURACY);
        assert!((lr_result.coefficients[3].coefficient - 0.11692186).abs() < TEST_ACCURACY);
        assert!((lr_result.coefficients[4].coefficient - 0.4192746).abs() < TEST_ACCURACY);
    }
}