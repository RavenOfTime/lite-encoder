//! Filters that are connected with each other, at work.
//!
//! Nothing is made before somebody asks for it: a filter that has nothing to
//! give asks those in front of it. So of long films only those pictures are in
//! memory that a filter needs next to each other.

use std::collections::VecDeque;

use super::stage::{Layer, Line, Shot, Sound};
use crate::run::Failure;

/// The most that waits between two filters.
const MOST_WAITING: u64 = 2 << 30;

/// What is on its way from one filter to another: pictures or sound.
#[derive(Default)]
pub struct Edge {
    shots: VecDeque<Shot>,
    sounds: VecDeque<Sound>,
    /// How many bytes wait here.
    weight: u64,
    /// Once nothing more comes, until when the last piece goes on: in
    /// nanoseconds, or in samples for sound.
    pub end: Option<i64>,
    /// Whether whatever comes now is not wanted.
    pub is_closed: bool,
}

impl Edge {
    pub fn is_empty(&self) -> bool {
        self.shots.is_empty() && self.sounds.is_empty()
    }

    pub fn close(&mut self) {
        self.is_closed = true;
        (self.shots, self.sounds, self.weight) = Default::default();
    }

    pub fn push<T: Piece>(&mut self, piece: T) {
        if !self.is_closed {
            self.weight += piece.weight();
            T::queue(self).push_back(piece);
        }
    }

    pub fn pop<T: Piece>(&mut self) -> Option<T> {
        let piece = T::queue(self).pop_front()?;
        self.weight = self.weight.saturating_sub(piece.weight());
        Some(piece)
    }
}

/// What an [`Edge`] can hold.
pub trait Piece: Sized {
    fn queue(edge: &mut Edge) -> &mut VecDeque<Self>;

    /// How many bytes it takes.
    fn weight(&self) -> u64;
}

impl Piece for Shot {
    fn queue(edge: &mut Edge) -> &mut VecDeque<Self> {
        &mut edge.shots
    }

    fn weight(&self) -> u64 {
        self.layer.as_ref().map_or(0, |layer| layer.weight())
    }
}

impl Piece for Sound {
    fn queue(edge: &mut Edge) -> &mut VecDeque<Self> {
        &mut edge.sounds
    }

    fn weight(&self) -> u64 {
        4 * self.samples.len() as u64
    }
}

impl Layer {
    pub fn weight(&self) -> u64 {
        let pictures = std::iter::once(&self.picture).chain(&self.alpha);
        pictures.flat_map(|picture| &picture.planes).map(|plane| plane.len() as u64).sum()
    }
}

/// What came of a call to [`Worker::work`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    /// It went on, and can be called again.
    Some,
    /// It needs another piece from this one of its inputs, or its end.
    Needs(usize),
    /// Nothing more will come. The ends of all outputs are set.
    Done,
}

/// The inputs and outputs of a filter.
pub struct Ports<'a> {
    edges: &'a mut [Edge],
    inputs: &'a [usize],
    outputs: &'a [usize],
}

impl Ports<'_> {
    pub fn input(&mut self, number: usize) -> &mut Edge {
        &mut self.edges[self.inputs[number]]
    }

    /// How many outputs there are.
    pub fn outputs(&self) -> usize {
        self.outputs.len()
    }

    pub fn output(&mut self, number: usize) -> &mut Edge {
        &mut self.edges[self.outputs[number]]
    }
}

/// A filter with any number of inputs and outputs, or what gives the first
/// pictures and sounds.
pub trait Worker {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure>;

    /// Whether the number of pictures or their times depend on what is in them.
    fn looks_at_pictures(&self) -> bool {
        false
    }
}

impl<T: Piece> Worker for Line<T> {
    fn work(&mut self, ports: &mut Ports) -> Result<Work, Failure> {
        loop {
            if ports.output(0).is_closed {
                ports.input(0).close();
                ports.output(0).end = Some(0);
                return Ok(Work::Done);
            }
            if let Some(piece) = self.next()? {
                ports.output(0).push(piece);
                return Ok(Work::Some);
            }
            if let Some(end) = self.end() {
                ports.output(0).end = Some(end);
                return Ok(Work::Done);
            }
            let input = ports.input(0);
            if self.is_full() {
                input.close();
                self.finish(i64::MAX);
            } else if let Some(piece) = input.pop() {
                self.push(piece);
            } else if let Some(end) = input.end {
                self.finish(end);
            } else {
                return Ok(Work::Needs(0));
            }
        }
    }

    fn looks_at_pictures(&self) -> bool {
        Line::looks_at_pictures(self)
    }
}

/// A filter, and the numbers of its edges.
pub struct Node {
    pub worker: Box<dyn Worker>,
    pub inputs: Vec<usize>,
    pub outputs: Vec<usize>,
    /// What to call it in a message.
    pub name: String,
}

/// All filters of a graph at work.
pub struct Flow {
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    /// The nodes that each edge comes from and goes to.
    from: Vec<usize>,
    to: Vec<Option<usize>>,
}

impl Flow {
    /// Every edge has to come from one node, and go to one or to none.
    pub fn new(nodes: Vec<Node>, edges: usize) -> Self {
        let (mut from, mut to) = (vec![0; edges], vec![None; edges]);
        for (number, node) in nodes.iter().enumerate() {
            node.outputs.iter().for_each(|&edge| from[edge] = number);
            node.inputs.iter().for_each(|&edge| to[edge] = Some(number));
        }
        let edges = (0..edges).map(|_| Edge::default()).collect();
        Flow { nodes, edges, from, to }
    }

    pub fn looks_at_pictures(&self) -> bool {
        self.nodes.iter().any(|node| node.worker.looks_at_pictures())
    }

    /// Nobody takes what comes here, unless another filter does.
    pub fn close_end(&mut self, edge: usize) {
        if self.to[edge].is_none() {
            self.edges[edge].close();
        }
    }

    pub fn edge(&mut self, edge: usize) -> &mut Edge {
        &mut self.edges[edge]
    }

    fn work(&mut self, node: usize) -> Result<Work, Failure> {
        let Node { worker, inputs, outputs, .. } = &mut self.nodes[node];
        let mut ports = Ports { edges: &mut self.edges, inputs, outputs };
        let work = worker.work(&mut ports)?;
        if work == Work::Done {
            outputs.iter().for_each(|&edge| _ = self.edges[edge].end.get_or_insert(0));
        }
        Ok(work)
    }

    /// Go on until there is something on an edge, or until nothing more comes.
    /// Then it returns `false`.
    pub fn fill(&mut self, edge: usize) -> Result<bool, Failure> {
        let node = self.from[edge];
        loop {
            if !self.edges[edge].is_empty() {
                return Ok(true);
            }
            if self.edges[edge].end.is_some() {
                return Ok(false);
            }
            match self.work(node)? {
                Work::Some => self.hand_on(node, edge)?,
                Work::Done => {}
                Work::Needs(input) => {
                    let Node { inputs, name, .. } = &self.nodes[node];
                    let input = inputs[input];
                    let Edge { end, is_closed, .. } = self.edges[input];
                    if is_closed || end.is_some() || !self.edges[input].is_empty() {
                        let reason = format!("`{name}` doesn't go on with what it has");
                        return Err(lite_encoder::Error::Decode(reason).into());
                    }
                    self.fill(input)?;
                }
            }
        }
    }

    /// Pictures that `node` made for others than the one who asked go through as
    /// many filters as they can: one of those may leave them out.
    fn hand_on(&mut self, node: usize, asked: usize) -> Result<(), Failure> {
        /// A filter such as `loop` could go on without end.
        const STEPS: usize = 4;

        for place in 0..self.nodes[node].outputs.len() {
            let edge = self.nodes[node].outputs[place];
            let Edge { weight, is_closed, .. } = self.edges[edge];
            if weight > MOST_WAITING {
                return Err(Failure::unsupported(format!(
                    "more than {} GB would have to wait between two filters, behind `{}`: one of \
                     its outputs is needed long before the other. Give the input twice in place \
                     of that",
                    MOST_WAITING >> 30,
                    self.nodes[node].name
                )));
            }
            let Some(next) = self.to[edge].filter(|_| edge != asked && !is_closed) else {
                continue;
            };
            for _ in 0..STEPS {
                if self.edges[edge].is_empty() || self.work(next)? != Work::Some {
                    break;
                }
                self.hand_on(next, edge)?;
            }
        }
        Ok(())
    }
}
