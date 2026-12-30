struct Config {
  alpha: f32,
  beta: f32,
  gamma: f32,
  scale: f32,
  rows: u32,
  cols: u32,
}

@group(0) @binding(0) var<uniform> config: Config;

@group(0) @binding(1) var<storage, read> inputBuffer: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputBuffer: array<f32>;

fn isEdge(row: u32, col: u32) -> bool {
  return
    row == 0 || row >= config.rows - 2 || col == 0 || col >= config.cols - 2;
}

fn getValueOrZero(row: u32, col: u32) -> f32 {
  if (row < 0 || row >= config.rows || col < 0 || col >= config.cols) {
    return 0;
  }
  return inputBuffer[row * config.cols + col];
}

fn isReceptive(row: u32, col: u32) -> bool {
  var shift: u32 = 0;
  if (col % 2 == 0) {
    shift = 1;
  }
  return
    getValueOrZero(row, col) >= 1
      || getValueOrZero(row + shift - 1, col + 1) >= 1
      || getValueOrZero(row + shift - 1, col - 1) >= 1
      || getValueOrZero(row - 1, col) >= 1
      || getValueOrZero(row + 1, col) >= 1
      || getValueOrZero(row + shift, col - 1) >= 1
      || getValueOrZero(row + shift, col + 1) >= 1;
}

fn uMinus(row: u32, col: u32) -> f32 {
  if (isReceptive(row, col)) {
    return 0;
  }
  return getValueOrZero(row, col);
}

fn uPlus(row: u32, col: u32) -> f32 {
  if (isEdge(row, col)) {
    return config.beta;
  }
  var shift: u32 = 0;
  if (col % 2 == 0) {
    shift = 1;
  }

  let sumSurround =
    uMinus(row - 1 + shift, col - 1)
      + uMinus(row - 1, col + 0)
      + uMinus(row + shift - 1, col + 1)
      + uMinus(row + shift, col - 1)
      + uMinus(row + 1, col + 0)
      + uMinus(row + shift, col + 1);

  let uHat = sumSurround / 6.0;

  let uMin = uMinus(row, col);

  return (1.0 - config.alpha / 2) * uMin + config.alpha / 2.0 * uHat;
}

fn vPlus(row: u32, col: u32) -> f32 {
  if (!isReceptive(row, col) || isEdge(row, col)) {
    return 0;
  }
  return getValueOrZero(row, col) + config.gamma;
}

@compute @workgroup_size(8, 8)
fn snowflakeIter(@builtin(global_invocation_id) id: vec3u) {
  let row = id.x;
  let col = id.y;
  outputBuffer[row * config.cols + col] = uPlus(row, col) + vPlus(row, col);
}

struct VsOutput {
  @builtin(position) position: vec4f,
  @location(0) water: f32,
}

const R3 = sqrt(3.0);
const R32 = R3 / 2.0;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VsOutput {
  let gridIndex = index / 18;
  let row = gridIndex / config.cols;
  let col = gridIndex % config.cols;

  var hex =
    array<vec2f, 6>(
      vec2f(-1, 0),
      vec2f(-0.5, R32),
      vec2f(0.5, R32),
      vec2f(1, 0),
      vec2f(0.5, -R32),
      vec2f(-0.5, -R32),
    );
  let triangleIdx = (index / 3) % 6;
  var triangle =
    array<vec2f, 3>(vec2f(0), hex[triangleIdx], hex[(triangleIdx + 1) % 6]);
  var ptHex = triangle[index % 3];
  ptHex =
    ptHex + vec2f(
      1.5 * f32(col) + 1.0,
      R3 * f32(row) + R32 + R32 * f32((col + 1) % 2),
    );
  ptHex = ptHex * config.scale + vec2f(-1, -1);

  var out: VsOutput;
  out.position = vec4f(ptHex, 0, 1);
  out.water = getValueOrZero(row, col);

  return out;
}

@fragment
fn fs(@location(0) water: f32) -> @location(0) vec4f {
  if (water < 1) {
    return (water - config.beta + 0.1) * vec4f(0.25, 0.375, 0.5, 1) * 1;
  }
  var r = (water - 1) * 0.5 + 0.7;
  r = select(r, 0.7, r < 0.7);
  return vec4f(r, r, r, 1);
}
