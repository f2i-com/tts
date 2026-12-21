//! The optional WebGPU host sees one unpacked layer at a time, never a second
//! copy of the whole model. Rust remains the only TTSN reader. The four work
//! buffers and spectrum are reused across decoder, PostNet and vocoder.

use super::*;
use std::sync::Arc;

const HIDDEN: usize = 0;
const A: usize = 1;
const B: usize = 2;
const MEL: usize = 3;
const SPECTRUM: usize = 4;

// Projection epilogues, shared with the WGSL shader.
const LINEAR: usize = 0;
const GELU: usize = 1;
const ADD: usize = 2;
const SCALED_ADD: usize = 3;

enum Layer<'a> {
    Project {
        from: usize,
        to: usize,
        w: &'a WeightMat,
        bias: &'a [f32],
        taps: usize,
        mode: usize,
        gamma: &'a [f32],
    },
    Norm {
        from: usize,
        to: usize,
        dw: Option<&'a DwConv1d>,
        norm: &'a LayerNorm,
        gelu: bool,
    },
}

impl<'a> Layer<'a> {
    fn linear(from: usize, to: usize, layer: &'a LinearLayer) -> Self {
        Self::Project {
            from,
            to,
            w: &layer.w,
            bias: &layer.b,
            taps: 1,
            mode: LINEAR,
            gamma: &[],
        }
    }

    fn conv(from: usize, to: usize, layer: &'a Conv1dLayer, mode: usize) -> Self {
        Self::Project {
            from,
            to,
            w: &layer.w,
            bias: &layer.b,
            taps: layer.k,
            mode,
            gamma: &[],
        }
    }

    fn norm(from: usize, to: usize, norm: &'a LayerNorm, gelu: bool) -> Self {
        Self::Norm {
            from,
            to,
            dw: None,
            norm,
            gelu,
        }
    }

    fn blocks(graph: &mut Vec<Self>, blocks: &'a [ConvNeXtBlock]) {
        for block in blocks {
            graph.push(Self::Norm {
                from: HIDDEN,
                to: A,
                dw: Some(&block.dw),
                norm: &block.norm,
                gelu: false,
            });
            graph.push(Self::Project {
                from: A,
                to: B,
                w: &block.pw1.w,
                bias: &block.pw1.b,
                taps: 1,
                mode: GELU,
                gamma: &[],
            });
            graph.push(Self::Project {
                from: B,
                to: HIDDEN,
                w: &block.pw2.w,
                bias: &block.pw2.b,
                taps: 1,
                mode: SCALED_ADD,
                gamma: &block.gamma,
            });
        }
    }

    // Shape [source, destination, inputs, outputs, taps, epilogue]. The host
    // binds the final four integers as the shader's uniform block.
    fn unpack(self, weights: &mut Vec<f32>) -> String {
        weights.clear();
        match self {
            Self::Project {
                from,
                to,
                w,
                bias,
                taps,
                mode,
                gamma,
            } => {
                let rows = w.rows();
                let inputs = w.cols() / taps;
                weights.resize(rows * w.cols(), 0.0);
                for (i, dst) in weights.chunks_exact_mut(w.cols()).enumerate() {
                    w.unpack_row(i, dst);
                }
                weights.extend_from_slice(bias);
                weights.extend_from_slice(gamma);
                format!(r#"["project",{from},{to},{inputs},{rows},{taps},{mode}]"#)
            }
            Self::Norm {
                from,
                to,
                dw,
                norm,
                gelu,
            } => {
                let channels = norm.w.len();
                let taps = if let Some(dw) = dw {
                    weights.extend_from_slice(&dw.w);
                    weights.extend_from_slice(&dw.b);
                    dw.k
                } else {
                    0
                };
                weights.extend_from_slice(&norm.w);
                weights.extend_from_slice(&norm.b);
                let mode = if gelu { GELU } else { LINEAR };
                format!(r#"["norm",{from},{to},{channels},{channels},{taps},{mode}]"#)
            }
        }
    }
}

impl NeuralVoice {
    pub(crate) fn gpu_layer(&self, index: usize, weights: &mut Vec<f32>) -> Option<String> {
        let mut graph = Vec::new();
        Layer::blocks(&mut graph, &self.dec_blocks);
        graph.push(Layer::norm(HIDDEN, A, &self.dec_norm, false));
        graph.push(Layer::linear(A, MEL, &self.mel_out));

        for (i, conv) in self.post_convs.iter().enumerate() {
            let from = if i == 0 { MEL } else { A };
            if let Some(norm) = self.post_norms.get(i) {
                graph.push(Layer::conv(from, B, conv, LINEAR));
                graph.push(Layer::norm(B, A, norm, true));
            } else {
                graph.push(Layer::conv(from, MEL, conv, ADD));
            }
        }
        graph.push(Layer::conv(MEL, A, &self.voc_embed, LINEAR));
        graph.push(Layer::norm(A, HIDDEN, &self.voc_norm, false));
        Layer::blocks(&mut graph, &self.voc_blocks);
        graph.push(Layer::norm(HIDDEN, A, &self.voc_final_norm, false));
        graph.push(Layer::linear(A, SPECTRUM, &self.voc_head));
        graph
            .into_iter()
            .nth(index)
            .map(|layer| layer.unpack(weights))
    }
}

pub(crate) struct Session {
    model: Arc<NeuralVoice>,
    plan: Plan,
    cfg: VoiceConfig,
    run: Utterance,
}

impl Session {
    pub(crate) fn new(model: Arc<NeuralVoice>, plan: Plan, mut cfg: VoiceConfig) -> Self {
        cfg.sanitize();
        let run = Utterance::new(&plan, &cfg);
        Self {
            model,
            plan,
            cfg,
            run,
        }
    }

    pub(crate) fn next(&mut self) -> Option<Vec<f32>> {
        self.run.next(&self.model, &self.cfg)
    }

    pub(crate) fn accept(&mut self, spec: &mut [f32]) -> Result<(), &'static str> {
        let frames = self.run.meta.len();
        if frames == 0 || spec.len() != frames * (2 * N_BINS) {
            return Err("Incorrect WebGPU spectrum size");
        }
        if !spec.iter().all(|v| v.is_finite()) || spec.iter().all(|&v| v == 0.0) {
            return Err("Invalid WebGPU spectrum");
        }
        tract::shape_spectrum(spec, &self.run.meta, &self.cfg);
        self.run.append(istft_1024_center(spec, frames), &self.cfg);
        Ok(())
    }

    pub(crate) fn finish(self) -> Speech {
        let mut speech = self.model.finish(self.run, &self.plan, &self.cfg);
        crate::apply_volume(&mut speech.samples, self.cfg.volume);
        speech
    }
}
