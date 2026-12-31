import "./style.css";
import shaders from "./shaders.wgsl?raw";

const PRESET = 4;

const BUFFER_SIZE = 1024 * 1024;

type State = {
  alpha: number;
  beta: number;
  gamma: number;
  iters: number;
  rows: number;
  cols: number;
};

export type Result<T> =
  { type: "error"; error: string } | { type: "ok"; value: T };

const snowflakeModule = (device: GPUDevice) => {
  return device.createShaderModule({
    label: "snowflake iter shader module",
    code: shaders,
  });
};

const start = async () => {
  const gpu = navigator?.gpu;
  const adapter = await gpu?.requestAdapter();
  const device = await adapter?.requestDevice();
  if (!device) {
    console.log("no device");
    return;
  }
  device.addEventListener("uncapturederror", (event) => {
    console.error("WebGPU error:", event.error.message);
  });

  const canvas = document.querySelector("canvas");
  if (!canvas) {
    console.log("no canvas");
    return;
  }
  const context = canvas.getContext("webgpu");
  if (!context) {
    console.log("no context");
    return;
  }
  const format = gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  const module = snowflakeModule(device);

  const configBuffer = device.createBuffer({
    label: "config buffer",
    size: 6 * 4,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const databufferDescriptor: GPUBufferDescriptor = {
    label: "data buffer",
    size: BUFFER_SIZE * 4,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  };
  const dataBufferA = device.createBuffer(databufferDescriptor);
  const dataBufferB = device.createBuffer(databufferDescriptor);

  const computePipelineDescriptor: GPUComputePipelineDescriptor = {
    compute: { module },
    layout: "auto",
  };
  const computePipeline = device.createComputePipeline(
    computePipelineDescriptor,
  );

  const renderPipelineDescriptor: GPURenderPipelineDescriptor = {
    vertex: { module },
    fragment: { module, targets: [{ format }] },
    layout: "auto",
  };
  const renderPipeline = device.createRenderPipeline(renderPipelineDescriptor);
  const bindGroupA = device.createBindGroup({
    label: "first compute bind group",
    layout: computePipeline.getBindGroupLayout(0),
    entries: [
      {
        binding: 0,
        resource: { buffer: configBuffer },
      },
      {
        binding: 1,
        resource: { buffer: dataBufferA },
      },
      {
        binding: 2,
        resource: { buffer: dataBufferB },
      },
    ],
  });
  const renderBindGroup = device.createBindGroup({
    label: "render bind group",
    layout: renderPipeline.getBindGroupLayout(0),
    entries: [
      {
        binding: 0,
        resource: { buffer: configBuffer },
      },
      {
        binding: 1,
        resource: { buffer: dataBufferA },
      },
    ],
  });
  const bindGroupB = device.createBindGroup({
    label: "second compute bind group",
    layout: computePipeline.getBindGroupLayout(0),
    entries: [
      {
        binding: 0,
        resource: { buffer: configBuffer },
      },
      {
        binding: 1,
        resource: { buffer: dataBufferB },
      },
      {
        binding: 2,
        resource: { buffer: dataBufferA },
      },
    ],
  });
  let presets: Array<State> = [
    {
      alpha: 2.0,
      beta: 0.9,
      gamma: 0.001,
      iters: 31,
      rows: 256,
      cols: 256,
    },
    {
      alpha: 1.62,
      beta: 0.528,
      gamma: 0.005,
      iters: 51,
      rows: 256,
      cols: 256,
    },
    {
      alpha: 0.94,
      beta: 0.827,
      gamma: 0.012,
      iters: 9,
      rows: 256,
      cols: 256,
    },
    {
      alpha: 1.62,
      beta: 0.522,
      gamma: 0.004,
      iters: 256,
      rows: 256,
      cols: 256,
    },
    {
      alpha: 1.62,
      beta: 0.521,
      gamma: 0,
      iters: 256,
      rows: 256,
      cols: 256,
    },
  ];
  let stateObj = presets[PRESET];
  const render = async ({ alpha, beta, gamma, rows, cols, iters }: State) => {
    const dataInput = [];
    const numElements = rows * cols;
    const scale = 2.0 / Math.sqrt(3) / Math.max(rows, cols);

    for (let i = 0; i < numElements; i++) {
      dataInput.push(beta);
    }
    dataInput[(rows / 2 - 1) * cols + cols / 2 - 1] = 1.0;
    device.queue.writeBuffer(
      configBuffer,
      0,
      new Float32Array([alpha, beta, gamma, scale]),
    );
    device.queue.writeBuffer(
      configBuffer,
      4 * 4,
      new Uint32Array([rows, cols]),
    );
    const dataArray = new Float32Array(dataInput);
    device.queue.writeBuffer(dataBufferA, 0, dataArray);

    const encoder = device.createCommandEncoder({ label: "enc" });
    const renderPassDescriptor: GPURenderPassDescriptor = {
      label: "our basic canvas renderPass",
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: [0.0, 0.0, 0.0, 1],
          loadOp: "clear",
          storeOp: "store",
        },
      ],
    };
    const pass = encoder.beginComputePass();
    for (let i = 0; i < iters; i++) {
      pass.setPipeline(computePipeline);
      pass.setBindGroup(0, bindGroupA);
      pass.dispatchWorkgroups(rows / 8, cols / 8);
      pass.setBindGroup(0, bindGroupB);
      pass.dispatchWorkgroups(rows / 8, cols / 8);
    }
    pass.end();
    const renderPass = encoder.beginRenderPass(renderPassDescriptor);
    renderPass.setPipeline(renderPipeline);
    renderPass.setBindGroup(0, renderBindGroup);
    renderPass.draw(18 * numElements);
    renderPass.end();
    const buffer = encoder.finish();
    device.queue.submit([buffer]);
  };

  const addListener = <K extends keyof State>(
    k: K,
    parseFunc: (inputValue: string) => State[K],
    printFunc: (value: State[K]) => string = String,
  ) => {
    const element = document.getElementById(k);
    if (!element) {
      return;
    }
    const url = new URL(window.location.href);

    const valueFromSearchParams = url.searchParams.get(k);
    if (valueFromSearchParams) {
      stateObj[k] = parseFunc(valueFromSearchParams);
    }

    url.searchParams.set(k, printFunc(stateObj[k]));
    window.history.replaceState({}, "", url);

    element.addEventListener("change", (evt) => {
      const url = new URL(window.location.href);
      const newValue = (evt.target as HTMLInputElement).value;
      stateObj[k] = parseFunc(newValue);
      url.searchParams.set(k, newValue);
      window.history.replaceState({}, "", url);
      render(stateObj);
    });
    (element as HTMLInputElement).value = String(stateObj[k]);
  };
  addListener("alpha", parseFloat);
  addListener("beta", parseFloat);
  addListener("gamma", parseFloat);
  addListener("iters", parseInt);
  addListener("rows", parseInt);
  addListener("cols", parseInt);
  render(stateObj);
};

(async () => {
  await start();
  return;
})();
