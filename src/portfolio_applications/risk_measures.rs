use ndarray::Array1;
use crate::error::DigiFiError;
use crate::utilities::maths_utils::definite_integral;
use crate::statistics::{ProbabilityDistribution, percentile};
use crate::technical_indicators::maximum_drawdown;


/// Measure of return of investment in terms of risk for a specific time period.
/// 
/// # Input
/// - `price_array`: Historical price series of the instrument
/// 
/// # Output
/// - Risk-return ratio (RRR)
/// 
/// Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Risk_return_ratio>
/// - Original Source: N/A
/// 
/// # Examples
///
/// ```rust
/// use ndarray::Array1;
/// use digifi::portfolio_applications::risk_measures::risk_return_ratio;
///
/// #[cfg(feature = "sample_data")]
/// fn test_risk_return_ratio() -> () {
///     use digifi::utilities::SampleData;
///
///     // Get test data
///     let sample: SampleData = SampleData::Portfolio; 
///     let (_, mut sample_data) = sample.load_sample_data();
///     let jpm: Array1<f64> = sample_data.remove("JPM").unwrap();
///     
///     // Risk-return ratio test
///     let rrr: f64 = risk_return_ratio(&jpm);
///     
///     assert!(0.0 < rrr);
/// }
/// ```
pub fn risk_return_ratio(price_array: &Array1<f64>) -> f64 {
    let len: usize = price_array.len();
    if len < 2 { return 0.0; }
    let return_: f64 = 100.0 * (price_array[len - 1] - price_array[0]) / price_array[0];
    return_ / maximum_drawdown(price_array)
}


/// Measure for assessing the risk associated with an investment by comparing extreme gains to extreme losses.
/// 
/// Note: To calculate the tail ratio, the absolute value of `95th` percentile return is divided by the absolute
/// value of the `5th` percentile return
/// 
/// Note: The function accepts returns vector where returns can be defined in any way (e.g., percent change, log-return, etc.)
/// 
/// # Input
/// - `returns`: Array of returns
/// 
/// # Output
/// - Tail ratio
/// 
/// # Errors
/// - Returns an error if the length of `returns` is less than `2`.
/// 
/// # Examples
///
/// ```rust
/// use ndarray::Array1;
/// use digifi::utilities::data_transformations::percent_change;
/// use digifi::portfolio_applications::risk_measures::tail_ratio;
///
/// #[cfg(feature = "sample_data")]
/// fn test_tail_ratio() -> () {
///     use digifi::utilities::SampleData;
///
///     // Get test data
///     let sample: SampleData = SampleData::Portfolio; 
///     let (_, mut sample_data) = sample.load_sample_data();
///     let jpm: Array1<f64> = sample_data.remove("JPM").unwrap();
///     
///     // Tail ratio test
///     let returns: Array1<f64> = percent_change(&jpm);
///     let tr: f64 = tail_ratio(&returns).unwrap();
/// 
///     assert!(0.0 < tr && tr < 2.5);
/// }
/// ```
pub fn tail_ratio(returns: &Array1<f64>) -> Result<f64, DigiFiError> {
    let p95: f64 = percentile(returns, 95.0)?;
    let p5: f64 = percentile(returns, 5.0)?;
    Ok(p95.abs() / p5.abs())
}


/// Measure of the risk of a portfolio estimating how much a portfolio can lose in a specified period.
/// 
/// Note: This function uses the convention where 95% V@R of $1 million means that $1 million is the maximum possible loss
/// in the specified time horizon after excluding all worse outcomes whose combined probability is at most 5%.
/// 
/// Note: This V@R implementation assumes that the distribution provided is the distribution of losses (i.e., the positive numbers are losses,
/// negative numbers are profits).
/// 
/// Note: The V@R is quoted as a positive number, if V@R is negative it implies that the portfolio has very high chance of making a profit.
/// 
/// # Input
/// - `alpha`: Probability level for V@R
/// - `losses_distribution`: Probability distribution object with an inverse CDF method
/// 
/// # Output
/// - Value at risk (V@R)
/// 
/// # Errors
/// - Returns an error if the argument `alpha` is not in the range \[0, 1\].
///
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Value_at_risk#>
/// - Original Source: N/A
///
/// # Examples
///
/// ```rust
/// use ndarray::arr1;
/// use digifi::utilities::TEST_ACCURACY;
/// use digifi::statistics::{ProbabilityDistribution, NormalDistribution};
/// use digifi::portfolio_applications::value_at_risk;
///
/// let norm_dist: NormalDistribution = NormalDistribution::build(0.0, 1.0).unwrap();
///
/// assert!((value_at_risk(0.95, &norm_dist).unwrap() - 1.6447718627498997).abs() < 1_000_000.0 * TEST_ACCURACY);
/// ```
pub fn value_at_risk(alpha: f64, losses_distribution: &impl ProbabilityDistribution) -> Result<f64, DigiFiError> {
    if (alpha < 0.0) || (1.0 < alpha) {
        return Err(DigiFiError::ParameterConstraint {
            title: "Value at Risk".to_owned(),
            constraint: "The argument `alpha` must be in the range `[0, 1]`.".to_owned(),
        });
    }
    Ok(losses_distribution.inverse_cdf(alpha)?)
}


/// Measure of the risk of a portfolio that evaluates the expected return of a portfolio in the worst percentage of cases.
/// 
/// Note: This function uses the convention where ES at 95% is the expected shortfall of the 5% of worst cases.
/// 
/// # Input
/// - `alpha`: Probability level for ES
/// - `losses_distribution`: Probability distribution object with an inverse CDF method
/// 
/// # Output
/// - Expected shortfall (ES)
/// 
/// # Errors
/// - Returns an error if the argument `alpha` is not in the range \[0, 1\].
///
/// # Links
/// - Wikipedia: <https://en.wikipedia.org/wiki/Expected_shortfall>
/// - Original Source: N/A
///
/// # Examples
///
/// ```rust
/// use ndarray::arr1;
/// use digifi::utilities::TEST_ACCURACY;
/// use digifi::statistics::{ProbabilityDistribution, NormalDistribution};
/// use digifi::portfolio_applications::expected_shortfall;
///
/// let norm_dist: NormalDistribution = NormalDistribution::build(0.0, 1.0).unwrap();
///
/// let es: f64 = expected_shortfall(0.95, &norm_dist).unwrap();
/// 
/// let theor: f64 = norm_dist.pdf(norm_dist.inverse_cdf(0.95).unwrap()).unwrap() / 0.05;
/// assert!((es - theor).abs() < 10_000_000.0 * TEST_ACCURACY);
/// ```
pub fn expected_shortfall(alpha: f64, losses_distribution: &impl ProbabilityDistribution) -> Result<f64, DigiFiError> {
    if (alpha < 0.0) || (1.0 < alpha) {
        return Err(DigiFiError::ParameterConstraint {
            title: "Expected Shortfall".to_owned(),
            constraint: "The argument `alpha` must be in the range `[0, 1]`.".to_owned(),
        });
    }
    let f = |p| { value_at_risk(p, losses_distribution).unwrap() };
    Ok(definite_integral(f, alpha, 1.0, 1_000_000) / (1.0 - alpha))
}


#[cfg(test)]
mod tests {
    #[cfg(all(test, feature = "sample_data"))]
    use ndarray::Array1;
    use crate::statistics::ProbabilityDistribution;
    use crate::utilities::TEST_ACCURACY;
    #[cfg(all(test, feature = "sample_data"))]
    use crate::utilities::sample_data::SampleData;
    use crate::statistics::continuous_distributions::NormalDistribution;

    #[cfg(all(test, feature = "sample_data"))]
    #[test]
    fn unit_test_risk_return_ratio() -> () {
        use crate::portfolio_applications::risk_measures::risk_return_ratio;
        let sample: SampleData = SampleData::Portfolio;
        let (_, mut sample_data) = sample.load_sample_data();
        let jpm: Array1<f64> = sample_data.remove("JPM").unwrap();
        let rrr: f64 = risk_return_ratio(&jpm);
        assert!(0.0 < rrr);
    }

    #[cfg(all(test, feature = "sample_data"))]
    #[test]
    fn unit_test_tail_ratio() -> () {
        use crate::portfolio_applications::risk_measures::tail_ratio;
        use crate::utilities::data_transformations::percent_change;
        let sample: SampleData = SampleData::Portfolio;
        let (_, mut sample_data) = sample.load_sample_data();
        let jpm: Array1<f64> = sample_data.remove("JPM").unwrap();
        let returns: Array1<f64> = percent_change(&jpm);
        let tr: f64 = tail_ratio(&returns).unwrap();
        assert!(0.0 < tr && tr < 2.5);
    }

    #[test]
    fn unit_test_value_at_risk() -> () {
        use crate::portfolio_applications::risk_measures::value_at_risk;
        let norm_dist: NormalDistribution = NormalDistribution::build(0.0, 1.0).unwrap();
        assert!((value_at_risk(0.95, &norm_dist).unwrap() - 1.6447718627498997).abs() < 1_000_000.0 * TEST_ACCURACY);
    }

    #[test]
    fn unit_test_expected_shortfall() -> () {
        use crate::portfolio_applications::risk_measures::expected_shortfall;
        let norm_dist: NormalDistribution = NormalDistribution::build(0.0, 1.0).unwrap();
        let es: f64 = expected_shortfall(0.95, &norm_dist).unwrap();
        let theor: f64 = norm_dist.pdf(norm_dist.inverse_cdf(0.95).unwrap()).unwrap() / 0.05;
        assert!((es - theor).abs() < 10_000_000.0 * TEST_ACCURACY);
    }
}