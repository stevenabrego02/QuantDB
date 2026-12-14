// Black-Scholes pricing and Greeks (European, continuous dividend yield q).
export function normCdf(x: number): number {
  // Abramowitz-Stegun 7.1.26 via erf
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-z * z);
  return 0.5 * (1 + sign * y);
}

export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
}

export interface BsResult {
  price: number;
  delta: number;
  gamma: number;
  theta: number; // per calendar day
  vega: number; // per 1 vol point
}

export function blackScholes(
  type: 'call' | 'put',
  S: number,
  K: number,
  T: number, // years
  sigma: number,
  r = 0.04,
  q = 0.0,
): BsResult {
  if (T <= 0 || sigma <= 0) {
    const intrinsic = type === 'call' ? Math.max(S - K, 0) : Math.max(K - S, 0);
    const delta = type === 'call' ? (S > K ? 1 : 0) : S < K ? -1 : 0;
    return { price: intrinsic, delta, gamma: 0, theta: 0, vega: 0 };
  }
  const sqrtT = Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT);
  const d2 = d1 - sigma * sqrtT;
  const dfq = Math.exp(-q * T);
  const dfr = Math.exp(-r * T);
  const pdf = normPdf(d1);
  const gamma = (dfq * pdf) / (S * sigma * sqrtT);
  const vega = (S * dfq * pdf * sqrtT) / 100;
  if (type === 'call') {
    const price = S * dfq * normCdf(d1) - K * dfr * normCdf(d2);
    const theta =
      (-(S * dfq * pdf * sigma) / (2 * sqrtT) - r * K * dfr * normCdf(d2) + q * S * dfq * normCdf(d1)) / 365;
    return { price, delta: dfq * normCdf(d1), gamma, theta, vega };
  }
  const price = K * dfr * normCdf(-d2) - S * dfq * normCdf(-d1);
  const theta =
    (-(S * dfq * pdf * sigma) / (2 * sqrtT) + r * K * dfr * normCdf(-d2) - q * S * dfq * normCdf(-d1)) / 365;
  return { price, delta: dfq * (normCdf(d1) - 1), gamma, theta, vega };
}
