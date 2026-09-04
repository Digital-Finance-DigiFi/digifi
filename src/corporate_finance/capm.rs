use ndarray::Array1;
#[cfg(feature = "serde")]
use serde::{Serialize, Deserialize};
use crate::error::{DigiFiError, ErrorTitle};
use crate::utilities::{compare_len, FeatureCollection};
use crate::statistics::{covariance, LinearRegressionSettings, LinearRegressionResult, LinearRegressionAnalysis};


/// Basic Capital Asset Pricing Model (CAPM). This function computes risk premium (i.e., E[R_{A}] - R_{rf}).
/// 
/// # Input
/// - `market_returns`: Time series of market returns
/// - `rf`: Time series of risk-free rate of return
/// - `alpha`: y-axis intersection of the CAPM
/// - `beta`: Sensitivity of the asset with respect to premium market returns
/// 
/// # Output
/// - Risk premiums (i.e., asset return premium)
/// 
/// # LaTeX Formula
/// - E[R_{A}] - R_{rf} = \\alpha + \\beta_{M}(E[R_{M}] - R_{rf})
/// 
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Capital_asset_pricing_model>
/// - Original Source: N/A
pub fn capm(market_return: f64, rf: f64, alpha: f64, beta: f64) -> f64 {
    (market_return - rf) * beta + alpha
}


/// Basic Capital Asset Pricing Model (CAPM). This function computes beta.
/// 
/// # Input
/// - `market_returns`: Time series of market returns
/// - `rf`: Time series of risk-free rate of return
/// - `alpha`: y-axis intersection of the CAPM
/// - `risk_premium`: Risk premium (i.e., asset return premium)
/// 
/// # Output
/// - Beta (Sensitivity of the asset with respect to premium market returns)
/// 
/// # LaTeX Formula
/// - \\beta_{M} = \\frac{E[R_{A}] - R_{rf} - \\alpha}{E[R_{M}] - R_{rf}}
/// 
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Capital_asset_pricing_model>
/// - Original Source: N/A
pub fn capm_beta(market_return: f64, rf: f64, alpha: f64, risk_premium: f64) -> f64 {
    (risk_premium - alpha) / (market_return - rf)
}


#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Parameters of CAPM model.
pub struct CAPMParams {
    /// y-axis intersept of the CAPM model
    pub alpha: Option<f64>,
    /// Sensitivity of the asset with respect to premium market returns
    pub beta: f64,
    /// Sensitivity of the asset with respect to SMB returns
    pub beta_s: Option<f64>,
    /// Sensitivity of the asset with respect to HML returns
    pub beta_h: Option<f64>,
    /// Sensitivity of the asset with respect to RMW returns
    pub beta_r: Option<f64>,
    /// Sensitivity of the asset with respect to CMA returns
    pub beta_c: Option<f64>,
    /// t-statistic of `alpha`
    pub alpha_t_test_t_score: Option<f64>,
    /// p-value of `alpha`
    pub alpha_t_test_p_value: Option<f64>,
    /// t-statistic of `beta`
    pub beta_t_test_t_score: Option<f64>,
    /// p-value of `beta`
    pub beta_t_test_p_value: Option<f64>,
    /// t-statistic of `beta_s`
    pub beta_s_t_test_t_score: Option<f64>,
    /// p-value of `beta_s`
    pub beta_s_t_test_p_value: Option<f64>,
    /// t-statistic of `beta_h`
    pub beta_h_t_test_t_score: Option<f64>,
    /// p-value of `beta_h`
    pub beta_h_t_test_p_value: Option<f64>,
    /// t-statistic of `beta_r`
    pub beta_r_t_test_t_score: Option<f64>,
    /// p-value of `beta_r`
    pub beta_r_t_test_p_value: Option<f64>,
    /// t-statistic of `beta_c`
    pub beta_c_t_test_t_score: Option<f64>,
    /// p-value of `beta_c`
    pub beta_c_t_test_p_value: Option<f64>,
}


#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum CAPMType {
    Standard,
    ThreeFactorFamaFrench {
        /// Difference in returns between a portfolio of "big" stocks and a portfolio of "small" stocks.
        smb: Array1<f64>,
        /// Difference in returns between a portfolio with "high" Book-to-Market ratio and a portfolio with "low" Book-to_market ratio.
        hml: Array1<f64>,
    },
    FiveFactorFamaFrench {
        /// Difference in returns between a portfolio of "big" stocks and a portfolio of "small" stocks.
        smb: Array1<f64>,
        /// Difference in returns between a portfolio with "high" Book-to-Market ratio and a portfolio with "low" Book-to_market ratio.
        hml: Array1<f64>,
        /// Difference in returns between a portfolio with "strong" profitability and a portfolio with "weak" profitability.
        rmw: Array1<f64>,
        /// Difference in returns between a portfolio with "high" inner investment and a portfolio with "low" inner investment.
        cma: Array1<f64>,
    },
}

impl CAPMType {
    /// Validates data inside each of the variants.
    ///
    /// # Errors
    /// - Returns an error if the length of any of the arrays do not match in length (i.e., `smb`, `hml`, `rmw`, `cma`)
    pub fn self_validate(&self) -> Result<(), DigiFiError> {
        match self {
            Self::Standard => Ok(()),
            Self::ThreeFactorFamaFrench { smb, hml } => {
                compare_len(&smb.iter(), &hml.iter(), "smb", "hml")
            },
            Self::FiveFactorFamaFrench { smb, hml, rmw, cma } => {
                compare_len(&smb.iter(), &hml.iter(), "smb", "hml")?;
                compare_len(&smb.iter(), &rmw.iter(), "smb", "rmw")?;
                compare_len(&smb.iter(), &cma.iter(), "smb", "cma")
            },
        }
    }
}


#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// Type of solution used for computing the parameters of the CAPM.
///
/// Note: `Covariance` solution type is only available for the `Standard` CAPM.
pub enum CAPMSolutionType {
    LinearRegression,
    Covariance,
}


#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
/// CAPM, three-factor and five-factor Famma-French models.
/// 
/// Contains methods for finding asset beta and predicting expected asset returns with the given beta.
/// 
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Capital_asset_pricing_model>
/// - Original Source: N/A
///
/// # Examples
///
/// ```rust
/// use digifi::utilities::TEST_ACCURACY;
/// use digifi::corporate_finance::{CAPMParams, CAPMSolutionType, CAPMType, CAPM};
///
/// #[cfg(feature = "sample_data")]
/// fn test_capm() -> () {
///     use digifi::utilities::SampleData;
///
///     let sample: SampleData = SampleData::CAPM; 
///     let (_, mut sample_data) = sample.load_sample_data();
///     let capm_type: CAPMType = CAPMType::FiveFactorFamaFrench {
///         smb: sample_data.remove("SMB").unwrap(), hml: sample_data.remove("HML").unwrap(),
///         rmw: sample_data.remove("RMW").unwrap(), cma: sample_data.remove("CMA").unwrap(),
///     };
///     let solution_type: CAPMSolutionType = CAPMSolutionType::LinearRegression;
///
///     let capm: CAPM = CAPM::build(sample_data.remove("Market").unwrap(), sample_data.remove("RF").unwrap(), capm_type, solution_type).unwrap();
///     let params: CAPMParams = capm.get_parameters(&sample_data.remove("Stock Returns").unwrap()).unwrap();
///
///     // The results were found using LinearRegression from sklearn
///     assert!((params.alpha.unwrap() - 0.01353015).abs() < TEST_ACCURACY);
///     assert!((params.beta - 1.37731033).abs() < TEST_ACCURACY);
///     assert!((params.beta_s.unwrap() - -0.38490771).abs() < TEST_ACCURACY);
///     assert!((params.beta_h.unwrap() - -0.58771487).abs() < TEST_ACCURACY);
///     assert!((params.beta_r.unwrap() - 0.11692186).abs() < TEST_ACCURACY);
///     assert!((params.beta_c.unwrap() - 0.4192746).abs() < TEST_ACCURACY);
/// }
/// ```
pub struct CAPM {
    /// Time series of market returns
    market_returns: Array1<f64>,
    /// Time series of risk-free rate of return
    rf: Array1<f64>,
    /// Type of CAPM (i.e., `Standard`, `ThreeFactorFamaFrench`, ot `FiveFactorFamaFrench`)
    capm_type: CAPMType,
    /// Type of solution to use (i.e., `Covariance` - works only for the `Standard` CAPM, or `LinearRegression`)
    solution_type: CAPMSolutionType,
}

impl CAPM {
    /// Creates a new `CAPM` instance.
    /// 
    /// # Input
    /// - `market_returns`: Time series of market returns
    /// - `rf`: Time series of risk-free rate of return
    /// - `capm_type`: Type of CAPM (i.e., `Standard`, `ThreeFactorFamaFrench`, ot `FiveFactorFamaFrench`)
    /// - `solution_type`: Type of solution to use (i.e., `Covariance` - works only for the `Standard` CAPM, or `LinearRegression`)
    ///
    /// # Errors
    /// - Returns an error if the length of the market_returns array does not match any other array (i.e., `rf`, `smb`, `hml`, `rmw`, `cma`).
    /// - Returns an error if covariance solution type used with non-standard CAPM.
    pub fn build(market_returns: Array1<f64>, rf: Array1<f64>, capm_type: CAPMType, solution_type: CAPMSolutionType) -> Result<Self, DigiFiError> {
        // Cross-validate the lengths of all arrays
        compare_len(&market_returns.iter(), &rf.iter(), "market_returns", "rf")?;
        capm_type.self_validate()?;
        match &capm_type {
            CAPMType::Standard => (),
            CAPMType::ThreeFactorFamaFrench { smb, .. } => {
                compare_len(&market_returns.iter(), &smb.iter(), "market_returns", "smb")?;
            },
            CAPMType::FiveFactorFamaFrench { smb, ..} => {
                compare_len(&market_returns.iter(), &smb.iter(), "market_returns", "smb")?;
            },
        };
        // Check solution type compatibility with the choice of the model.
        match capm_type {
            CAPMType::Standard => (),
            _ => {
                match solution_type {
                    CAPMSolutionType::Covariance => {
                        return Err(DigiFiError::ValidationError { title: "CAPM".to_owned(), details: "The `covariance` solution method is only available for the standard CAPM.".to_owned(), });
                    },
                    CAPMSolutionType::LinearRegression => (),
                }
            }
        }
        Ok(Self { market_returns, rf, capm_type, solution_type })
    }

    /// Computes the expected return premium of an asset/project given the risk-free rate, expected market return, SMB, HML, RMW, CMA and their betas.
    /// 
    /// # Input
    /// - `alpha`: y-axis intersection of the CAPM
    /// - `beta`: Sensitivity of the asset with respect to premium market returns
    /// - `beta_s`: Sensitivity of the asset with respect to SMB returns
    /// - `beta_h`: Sensitivity of the asset with respect to HML returns
    /// - `beta_r`: Sensitivity of the asset with respect to RMW returns
    /// - `beta_c`: Sensitivity of the asset with respect to CMA returns
    /// 
    /// # Output
    /// - Array of risk premiums (i.e., asset return premiums)
    /// 
    /// # LaTeX Formula
    /// - E[R_{A}] - R_{rf} = \\alpha + \\beta_{M}(E[R_{M}] - R_{rf}) + \\beta_{S}SMB + \\beta_{H}HML + \\beta_{R}RMW + \\beta_{C}CMA
    pub fn predict_asset_return(&self, alpha: f64, beta: f64, beta_s: f64, beta_h: f64, beta_r: f64, beta_c: f64) -> Result<Array1<f64>, DigiFiError> {
        let mut lin_reg: Array1<f64> = alpha + beta * (&self.market_returns - &self.rf);
        match &self.capm_type {
            CAPMType::Standard => (),
            CAPMType::ThreeFactorFamaFrench { smb, hml } => {
                lin_reg = lin_reg + (beta_s * smb) + (beta_h * hml);
            },
            CAPMType::FiveFactorFamaFrench { smb, hml, rmw, cma } => {
                lin_reg = lin_reg + (beta_s * smb) + (beta_h * hml) + (beta_r * rmw) + (beta_c * cma);
            },
        }
        Ok(lin_reg)
    }

    fn train(&self, risk_premium: &Array1<f64>) -> Result<CAPMParams, DigiFiError> {
        let mut fc: FeatureCollection = FeatureCollection::new();
        fc.add_constant = true;
        fc.add_feature((&self.market_returns - &self.rf).into_iter(), "Market Premium")?;
        match &self.capm_type {
            CAPMType::Standard => (),
            CAPMType::ThreeFactorFamaFrench { smb, hml } => {
                fc.add_feature(smb.iter(), "SMB")?;
                fc.add_feature(hml.iter(), "HML")?;
            },
            CAPMType::FiveFactorFamaFrench { smb, hml, rmw, cma } => {
                fc.add_feature(smb.iter(), "SMB")?;
                fc.add_feature(hml.iter(), "HML")?;
                fc.add_feature(rmw.iter(), "RMW")?;
                fc.add_feature(cma.iter(), "CMA")?;
            },
        }
        let mut settings: LinearRegressionSettings = LinearRegressionSettings::disable_all();
        settings.enable_t_test = true;
        let lra_result: LinearRegressionResult = LinearRegressionAnalysis::new(settings).run(&fc, &risk_premium)?;
        self.unstack_parameters(lra_result)
    }

    /// Converts an iterator over parameters of linear regression model to `CAPMParams` instance.
    fn unstack_parameters(&self, lra_result: LinearRegressionResult) -> Result<CAPMParams, DigiFiError> {
        let mut reg_params: CAPMParams = CAPMParams::default();
        // Alpha
        reg_params.alpha = lra_result.intercept.intercept;
        reg_params.alpha_t_test_t_score = lra_result.intercept.t_test_t_score;
        reg_params.alpha_t_test_p_value = lra_result.intercept.t_test_p_value;
        // Beta
        match lra_result.coefficients.iter().filter(|v| v.coefficient_name == Some("Market Premium".to_owned()) ).last() {
            Some(beta) => {
                reg_params.beta = beta.coefficient;
                reg_params.beta_t_test_t_score = beta.t_test_t_score;
                reg_params.beta_t_test_p_value = beta.t_test_p_value;
            },
            None => return Err(DigiFiError::Other { title: Self::error_title(), details: "No `beta` was found.".to_owned(), }),
        }
        // Beta SMB
        if let Some(beta_s) = lra_result.coefficients.iter().filter(|v| v.coefficient_name == Some("SMB".to_owned()) ).last() {
            reg_params.beta_s = Some(beta_s.coefficient);
            reg_params.beta_s_t_test_t_score = beta_s.t_test_t_score;
            reg_params.beta_s_t_test_p_value = beta_s.t_test_p_value;
        }
        // Beta HML
        if let Some(beta_h) = lra_result.coefficients.iter().filter(|v| v.coefficient_name == Some("HML".to_owned()) ).last() {
            reg_params.beta_h = Some(beta_h.coefficient);
            reg_params.beta_h_t_test_t_score = beta_h.t_test_t_score;
            reg_params.beta_h_t_test_p_value = beta_h.t_test_p_value;
        }
        // Beta RMW
        if let Some(beta_r) = lra_result.coefficients.iter().filter(|v| v.coefficient_name == Some("RMW".to_owned()) ).last() {
            reg_params.beta_r = Some(beta_r.coefficient);
            reg_params.beta_r_t_test_t_score = beta_r.t_test_t_score;
            reg_params.beta_r_t_test_p_value = beta_r.t_test_p_value;
        }
        // Beta CMA
        if let Some(beta_c) = lra_result.coefficients.iter().filter(|v| v.coefficient_name == Some("CMA".to_owned()) ).last() {
            reg_params.beta_c = Some(beta_c.coefficient);
            reg_params.beta_c_t_test_t_score = beta_c.t_test_t_score;
            reg_params.beta_c_t_test_p_value = beta_c.t_test_p_value;
        }
        Ok(reg_params)
    }

    /// Finds the values of parameters alpha and betas (if `Covariance` solution type is used, only beta is returned).
    /// 
    /// # Input
    /// - `risk_premium`: Array of risk premiums (i.e., asset return premiums)
    /// 
    /// # Output
    /// - Parameters of the chosen CAPM model
    pub fn get_parameters(&self, risk_premium: &Array1<f64>) -> Result<CAPMParams, DigiFiError> {
        compare_len(&risk_premium.iter(), &self.market_returns.iter(), "risk_premium", "market_returns")?;
        match self.solution_type {
            CAPMSolutionType::Covariance => {
                let numerator: f64 = covariance(risk_premium, &self.market_returns, 0)?;
                let denominator: f64 = covariance(&self.market_returns, &self.market_returns, 0)?;
                let mut result: CAPMParams = CAPMParams::default();
                result.beta = numerator / denominator;
                Ok(result)
            },
            CAPMSolutionType::LinearRegression => {
                self.train(risk_premium)
            },
        }
    }
}

impl ErrorTitle for CAPM {
    fn error_title() -> String {
        String::from("CAPM")
    }
}


#[cfg(all(test, feature = "sample_data"))]
mod tests {
    use crate::utilities::{TEST_ACCURACY, sample_data::SampleData};
    use crate::corporate_finance::capm::{CAPMParams, CAPMSolutionType, CAPMType, CAPM};

    #[test]
    fn unit_test_capm_get_parameters() -> () {
        let sample: SampleData = SampleData::CAPM; 
        let (_, mut sample_data) = sample.load_sample_data();
        let capm_type: CAPMType = CAPMType::FiveFactorFamaFrench {
            smb: sample_data.remove("SMB").unwrap(), hml: sample_data.remove("HML").unwrap(),
            rmw: sample_data.remove("RMW").unwrap(), cma: sample_data.remove("CMA").unwrap(),
        };
        let solution_type: CAPMSolutionType = CAPMSolutionType::LinearRegression;
        let capm: CAPM = CAPM::build(sample_data.remove("Market").unwrap(), sample_data.remove("RF").unwrap(), capm_type, solution_type).unwrap();
        let params: CAPMParams = capm.get_parameters(&sample_data.remove("Stock Returns").unwrap()).unwrap();
        // The results were found using LinearRegression from sklearn
        assert!((params.alpha.unwrap() - 0.01353015).abs() < TEST_ACCURACY);
        assert!((params.beta - 1.37731033).abs() < TEST_ACCURACY);
        assert!((params.beta_s.unwrap() - -0.38490771).abs() < TEST_ACCURACY);
        assert!((params.beta_h.unwrap() - -0.58771487).abs() < TEST_ACCURACY);
        assert!((params.beta_r.unwrap() - 0.11692186).abs() < TEST_ACCURACY);
        assert!((params.beta_c.unwrap() - 0.4192746).abs() < TEST_ACCURACY);
    }
}