//! Pulse shapes learned from adjacent inverse-filtered periods. The
//! oscillator supplies timing. Only the shape changes at a cycle boundary.
//! See tools/fit_cycles.py for the training and int8 export.
use super::tract_filter::Layer;
use super::{xorshift, OnceLock};

const N: usize = 64;
const K: usize = 8;
type Model = (Layer<128, 16>, Layer<K, N>);

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        let data: &[u8; 3200] = include_bytes!("cycles.bin");
        let mut bytes = std::hint::black_box(&data[..]);
        let layers = (Layer::read(&mut bytes), Layer::read(&mut bytes));
        assert!(bytes.is_empty());
        layers
    })
}

/// The same closure-aligned basis describes the mean residual and
/// differences around it. Keep the scale of the two terms independent.
pub(super) fn predict(h: &[f32; 128], strength: f32, pulse: &mut [f32; N]) -> [f32; K] {
    let (head, basis) = model();
    let y = head.forward(h);
    let delta = basis.forward(&std::array::from_fn(|k| y[k].clamp(-3., 3.)));
    let dc = delta.iter().sum::<f32>() / N as f32;
    for (v, d) in pulse.iter_mut().zip(delta) {
        *v += 0.329 * (d - dc);
    }
    let norm = (pulse.iter().map(|x| x * x).sum::<f32>() / N as f32)
        .max(1e-8)
        .sqrt()
        .recip();
    for v in pulse {
        *v *= norm;
    }
    std::array::from_fn(|k| strength * y[k + K].clamp(0., 0.45))
}

pub(super) struct Cycle {
    seed: u32,
    amount: f32,
    state: [f32; K],
    rate: [f32; N + 1],
    flow: [f32; N + 1],
}

impl Cycle {
    pub(super) fn new(seed: u32, variation: f32) -> Self {
        Self {
            seed: (seed ^ 0x94d049bb).max(1),
            amount: 1.937 * (2. * variation.clamp(0., 1.)).sqrt(),
            state: [0.; K],
            rate: [0.; N + 1],
            flow: [0.; N + 1],
        }
    }

    pub(super) fn clear(&mut self) {
        self.rate.fill(0.);
        self.flow.fill(0.);
        self.state.fill(0.);
    }

    pub(super) fn begin(&mut self, scales: [f32; K]) {
        if self.amount == 0. {
            return;
        }
        // Separate seeded stream. Neither the number of render calls
        // nor the turbulence generator chooses the next pulse.
        for z in &mut self.state {
            let mut g = 0.;
            for _ in 0..3 {
                self.seed = xorshift(self.seed);
                g += self.seed as i32 as f32 * (1. / 2147483648.);
            }
            *z = 0.6 * *z + 0.8 * g;
        }
        let x = std::array::from_fn(|k| scales[k] * self.state[k].clamp(-2.5, 2.5));
        let wave = model().1.forward(&x);
        // Start and finish at zero at the phase wrap, a little after
        // closure (phase .78). Remove the tapered mean before integrating
        // so neither pressure nor air flow accumulates across cycles.
        // Make the slope zero at both ends of each shoulder. Mirrored
        // samples still sum to one, so the window area stays at 56.
        let taper = |i: usize| {
            let t = (i.min(N - i) as f32 * 0.125).min(1.);
            t * t * (3. - 2. * t)
        };
        let mut sum = 0.;
        for i in 0..N {
            self.rate[i] = wave[(i + 14) % N] * taper(i);
            sum += self.rate[i];
        }
        let mean = sum / 56.;
        let mut integral = 0.;
        for i in 0..N {
            self.rate[i] = self.amount * (self.rate[i] - mean * taper(i));
            integral += self.rate[i];
            self.flow[i] = (integral - 0.5 * self.rate[i]) * (1. / 16.);
        }
    }

    #[inline]
    pub(super) fn at(&self, phase: f64) -> (f64, f64) {
        let x = phase as f32 * N as f32;
        let i = (x as usize).min(N - 1);
        let sample = |a: &[f32; N + 1]| f64::from(a[i] + (x - i as f32) * (a[i + 1] - a[i]));
        (sample(&self.rate), sample(&self.flow))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_derivative_has_zero_mean_and_closes_at_rest() {
        let mut cycle = Cycle::new(42, 0.5);
        for _ in 0..20 {
            let previous = cycle.rate;
            cycle.begin([0.30; K]);
            assert_ne!(previous, cycle.rate);
            assert!(cycle.rate.iter().sum::<f32>().abs() < 1e-5);
            assert_eq!(cycle.at(0.), (0., 0.));
            assert_eq!(cycle.at(1.), (0., 0.));
            for i in 0..N {
                let expected = (cycle.rate[i] + cycle.rate[i + 1]) / 32.;
                assert!((cycle.flow[i + 1] - cycle.flow[i] - expected).abs() < 1e-5);
            }
        }
        cycle.clear();
        assert_eq!(cycle.at(0.78), (0., 0.));
    }

    #[test]
    fn random_variation_is_repeatable_and_optional() {
        let render = |seed, amount| {
            let mut cycle = Cycle::new(seed, amount);
            cycle.begin([0.2; K]);
            cycle.begin([0.3; K]);
            cycle.rate
        };
        assert_eq!(render(17, 0.), [0.; N + 1]);
        assert_eq!(render(17, 0.5), render(17, 0.5));
        assert_ne!(render(17, 0.5), render(18, 0.5));
    }
}
