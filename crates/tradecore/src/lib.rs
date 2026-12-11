//! Small, allocation-free spot execution primitives shared by trading engines.
//! Inputs must be finite, nonnegative and validated by the caller. Money is in
//! one currency. No arrays, clock, I/O, Python, or exchange-specific rules.
#![forbid(unsafe_code)]

/// Shared directional permission for both share and pure-weight accounting.
pub fn direction_allowed(increasing: bool, can_buy: bool, can_sell: bool) -> bool {
    if increasing { can_buy } else { can_sell }
}

/// Broker commission plus directional tax and other fees.
#[derive(Clone, Copy, Debug, Default)]
pub struct FeeTerms {
    pub commission_rate: f64,
    pub commission_per_share: f64,
    pub commission_min: f64,
    pub commission_max_rate: Option<f64>,
    pub tax_rate: f64,
    pub fee_rate: f64,
    pub fee_per_share: f64,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Fees {
    pub commission: f64,
    pub tax: f64,
    pub other: f64,
}
impl FeeTerms {
    /// Charge a nonzero fill. The commission cap takes precedence over its floor.
    #[inline]
    pub fn charge(self, quantity: f64, price: f64) -> Fees {
        let amount = quantity * price;
        if amount <= 0.0 || quantity <= 0.0 {
            return Fees::default();
        }
        let mut commission = (self.commission_rate * amount + self.commission_per_share * quantity)
            .max(self.commission_min);
        if let Some(cap) = self.commission_max_rate {
            commission = commission.min(cap * amount);
        }
        Fees {
            commission,
            tax: self.tax_rate * amount,
            other: self.fee_rate * amount + self.fee_per_share * quantity,
        }
    }
}
/// Round a positive opening quantity down. step=0 permits fractional shares.
#[inline]
pub fn round_open(quantity: f64, minimum: f64, step: f64) -> f64 {
    if step == 0.0 {
        quantity.max(0.0)
    } else if quantity < minimum {
        0.0
    } else {
        minimum + ((quantity - minimum) / step).floor() * step
    }
}
/// A complete close may include odd lots; partial closes use the quantity step.
#[inline]
pub fn round_close(quantity: f64, position: f64, minimum: f64, step: f64) -> f64 {
    if quantity >= position || step == 0.0 {
        quantity.min(position).max(0.0)
    } else if quantity < minimum {
        0.0
    } else {
        (quantity / step).floor() * step
    }
}
/// Currency is in 1/10,000 units. Rates are parts per million.
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedFeeTerms {
    pub commission_ppm: i64,
    pub minimum: i64,
    pub commission_max_ppm: Option<i64>,
    pub buy_tax_ppm: i64,
    pub sell_tax_ppm: i64,
    pub fee_rate_buy_ppm: i64,
    pub fee_rate_sell_ppm: i64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FixedFees {
    pub commission: i64,
    pub tax: i64,
    pub other: i64,
}

/// Round up to the smallest ledger unit. An unrepresentable charge traps.
pub fn rate_ceil(notional: i64, ppm: i64) -> i64 {
    let product = i128::from(notional) * i128::from(ppm);
    i64::try_from((product + 999_999) / 1_000_000).expect("rate overflow")
}

impl FixedFeeTerms {
    pub fn charge(self, notional: i64, is_sell: bool) -> FixedFees {
        if notional <= 0 {
            return FixedFees::default();
        }
        let mut commission = rate_ceil(notional, self.commission_ppm).max(self.minimum);
        if let Some(cap) = self.commission_max_ppm {
            commission = commission.min(rate_ceil(notional, cap));
        }
        FixedFees {
            commission,
            tax: rate_ceil(
                notional,
                if is_sell {
                    self.sell_tax_ppm
                } else {
                    self.buy_tax_ppm
                },
            ),
            other: rate_ceil(
                notional,
                if is_sell {
                    self.fee_rate_sell_ppm
                } else {
                    self.fee_rate_buy_ppm
                },
            ),
        }
    }
}

/// Integer equivalent of round_open for whole-share accounts.
pub fn fixed_round_open(qty: i64, minimum: i64, step: i64) -> i64 {
    if step == 0 {
        return qty.max(0);
    }
    if qty < minimum {
        return 0;
    }
    minimum + (qty - minimum) / step * step
}

pub fn fixed_round_close(qty: i64, position: i64, minimum: i64, step: i64) -> i64 {
    if qty >= position || step == 0 {
        return qty.min(position).max(0);
    }
    if qty < minimum {
        return 0;
    }
    qty / step * step
}

/// A sell order can include the entire odd-lot component of the available
/// position. For step-one boards a sub-minimum order must close in full.
/// Inventory sufficiency is checked separately by the broker.
pub fn fixed_lot_valid(qty: i64, is_sell: bool, available: i64, minimum: i64, step: i64) -> bool {
    qty > 0
        && step > 0
        && ((qty >= minimum.max(step) && qty % step == 0)
            || (is_sell && (qty == available || (step > 1 && qty % step == available % step))))
}

pub fn fixed_dividend_net(gross: i64, tax_ppm: i64) -> (i64, i64) {
    let tax = rate_ceil(gross, tax_ppm);
    (gross.checked_sub(tax).expect("dividend overflow"), tax)
}

/// Balance-sheet values. Future variation margin can change cash independently
/// of spot principal; derivative margin belongs in `additional_margin` below.
#[derive(Clone, Copy, Debug, Default)]
pub struct Account {
    pub cash: f64,
    pub long: f64,
    pub short: f64,
}
impl Account {
    #[inline]
    pub fn equity(self) -> f64 {
        self.cash + self.long - self.short
    }
    #[inline]
    pub fn own_cash(self, short_proceeds_usable: bool) -> f64 {
        self.cash
            - if short_proceeds_usable {
                0.0
            } else {
                self.short
            }
    }
    #[inline]
    pub fn margin(self, long_rate: f64, short_rate: f64, additional_margin: f64) -> f64 {
        long_rate * self.long + short_rate * self.short + additional_margin
    }
}

/// Cash variation from a signed contract position between two price marks.
/// The caller chooses execution or settlement marks and applies fees separately.
#[inline]
pub fn futures_variation(contracts: f64, multiplier: f64, from: f64, to: f64) -> f64 {
    contracts * multiplier * (to - from)
}

/// Initial and maintenance collateral for a marked futures position.
#[inline]
pub fn futures_margin(contracts: f64, multiplier: f64, mark: f64, rate: f64) -> f64 {
    contracts.abs() * multiplier * mark * rate
}

/// Exchange commission or delivery fee: ad valorem plus per contract.
#[inline]
pub fn futures_charge(
    contracts: f64,
    multiplier: f64,
    price: f64,
    notional_rate: f64,
    per_contract: f64,
) -> f64 {
    contracts.abs() * (multiplier * price * notional_rate + per_contract)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_and_float_fees_agree_on_ledger_units() {
        for cap in [None, Some(100)] {
            let fixed = FixedFeeTerms {
                commission_ppm: 250,
                minimum: 50_000,
                commission_max_ppm: cap,
                buy_tax_ppm: 100,
                sell_tax_ppm: 500,
                fee_rate_buy_ppm: 10,
                fee_rate_sell_ppm: 10,
            };
            for sell in [false, true] {
                let float = FeeTerms {
                    commission_rate: 0.00025,
                    commission_min: 5.0,
                    commission_max_rate: cap.map(|r| r as f64 / 1e6),
                    tax_rate: if sell { 0.0005 } else { 0.0001 },
                    fee_rate: 1e-5,
                    ..Default::default()
                };
                for price in [0, 1_000, 40_000] {
                    let a = fixed.charge(price * 10_000, sell);
                    let b = float.charge(1.0, price as f64);
                    assert_eq!(
                        [a.commission, a.tax, a.other],
                        [b.commission, b.tax, b.other].map(|x| (x * 1e4).round() as i64)
                    );
                }
            }
        }
        assert_eq!(rate_ceil(1, 10), 1);
        assert_eq!(rate_ceil(i64::MAX, 1_000_000), i64::MAX);
        assert_eq!(fixed_dividend_net(123_456, 200_000), (98_764, 24_692));
        assert_eq!(fixed_dividend_net(50_000, 200_000), (40_000, 10_000));
    }

    #[test]
    #[should_panic(expected = "rate overflow")]
    fn oversized_fixed_rate_is_checked() {
        rate_ceil(i64::MAX, 1_000_001);
    }

    #[test]
    fn integer_lot_rounding_and_residual_orders() {
        for (minimum, step) in [(100, 100), (200, 1), (100, 1)] {
            for qty in 0..501 {
                assert_eq!(
                    fixed_round_open(qty, minimum, step) as f64,
                    round_open(qty as f64, minimum as f64, step as f64)
                );
                assert_eq!(
                    fixed_round_close(qty, 253, minimum, step) as f64,
                    round_close(qty as f64, 253.0, minimum as f64, step as f64)
                );
            }
            assert!(fixed_lot_valid(53, true, 53, minimum, step));
            assert!(!fixed_lot_valid(52, true, 53, minimum, step));
            assert!(!fixed_lot_valid(53, false, 53, minimum, step));
        }
        assert!(fixed_lot_valid(153, true, 253, 100, 100));
        assert!(!fixed_lot_valid(153, true, 253, 200, 1));
    }

    #[test]
    fn cap_wins() {
        let x = FeeTerms {
            commission_per_share: 0.01,
            commission_min: 5.0,
            commission_max_rate: Some(0.01),
            ..Default::default()
        }
        .charge(10.0, 2.0);
        assert_eq!(x.commission, 0.2);
    }
    #[test]
    fn lots_and_account() {
        assert_eq!(round_open(201.9, 200.0, 1.0), 201.0);
        assert_eq!(round_close(51.5, 51.5, 100.0, 100.0), 51.5);
        let a = Account {
            cash: 100.0,
            long: 200.0,
            short: 50.0,
        };
        assert_eq!(a.equity(), 250.0);
        assert_eq!(a.own_cash(false), 50.0);
        assert_eq!(a.margin(0.5, 1.0, 10.0), 160.0);
    }
    #[test]
    fn futures_primitives_are_signed_and_contract_based() {
        assert_eq!(futures_variation(2.0, 10.0, 100.0, 103.0), 60.0);
        assert_eq!(futures_variation(-2.0, 10.0, 100.0, 103.0), -60.0);
        assert_eq!(futures_margin(-2.0, 10.0, 103.0, 0.2), 412.0);
        assert_eq!(futures_charge(-2.0, 10.0, 100.0, 0.001, 3.0), 8.0);
    }
}
