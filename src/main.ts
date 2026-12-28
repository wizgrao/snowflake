import './style.css'


const PRESET = 4;

type State = { alpha: number, beta: number, gamma: number, scale: number, iters: number }


export type Result<T> =
    | { type: "error", error: string }
    | { type: "ok", value: T }

const snowflakeModule = (device: GPUDevice) => {
    const shader = /* wgsl */`
    struct Config {
        alpha: f32,
        beta: f32, 
        gamma: f32,
        scale: f32,

        rows: u32,
        cols: u32
    }
    @group(0) @binding(0) var<uniform> config: Config;

    @group(0) @binding(1) var<storage, read> inputBuffer: array<f32>;
    @group(0) @binding(2) var<storage, read_write> outputBuffer: array<f32>;

    fn isEdge(row: u32, col: u32) -> bool {
        return row == 0 || row >= config.rows - 2 || col == 0 || col >= config.cols - 2;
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
        return getValueOrZero(row, col) >= 1 || 
        getValueOrZero(row+ shift -1, col + 1) >= 1 || 
        getValueOrZero(row + shift -1, col - 1) >= 1 || 
        getValueOrZero(row-1, col) >= 1 || 
        getValueOrZero(row+1, col) >= 1 || 
        getValueOrZero(row + shift, col - 1) >= 1 || 
        getValueOrZero(row + shift, col + 1) >= 1;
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

        let sumSurround = uMinus(row -1 + shift, col - 1) + uMinus(row - 1, col + 0) + uMinus(row + shift - 1, col + 1) + 
                          uMinus(row  + shift, col - 1) + uMinus(row + 1, col + 0) + uMinus(row + shift, col + 1);

        let uHat = sumSurround / 6.0;

        let uMin = uMinus(row, col);

        return (1.0 - config.alpha/2) * uMin + config.alpha/2.0*uHat;
    }

    fn vPlus(row: u32, col: u32) -> f32 {
        if (!isReceptive(row, col) || isEdge(row, col)) {
            return 0;
        }
        return getValueOrZero(row, col) + config.gamma;
    }


    @compute
    @workgroup_size(8,8)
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
    const R32 = R3/2.0;
    @vertex fn vs(@builtin(vertex_index) index: u32) -> VsOutput {
        let gridIndex = index / 18;
        let row = gridIndex / config.cols;
        let col = gridIndex % config.cols;

        var hex = array<vec2f, 6>(vec2f(-1, 0), vec2f(-0.5, R32), vec2f(0.5, R32), vec2f(1, 0), vec2f(0.5, -R32), vec2f(-0.5, -R32));
        let triangleIdx = (index / 3) % 6;
        var triangle = array<vec2f, 3>(vec2f(0), hex[triangleIdx], hex[(triangleIdx + 1) % 6]);
        var ptHex = triangle[index % 3];
        ptHex = ptHex + vec2f(1.5 * f32(col) + 1.0, R3 * f32(row) + R32 + R32*f32((col+1) % 2));
        ptHex = ptHex * config.scale + vec2f(-1,-1) ;
        
        var out: VsOutput;
        out.position = vec4f(ptHex, 0, 1);
        out.water = getValueOrZero(row, col);

        return out;
    }

    @fragment fn fs(@location(0) water: f32) -> @location(0) vec4f {
        if (water < 1) {
            return (water - config.beta + 0.1) * vec4f(0.25, 0.375, 0.5, 1) *1 ;
        }
        var r = (water-1)*0.5  + 0.7;
        r = select(r, 0.7, r < 0.7);
        return vec4f(r, r, r, 1);
    }
    `
    return device.createShaderModule({ label: "snowflake iter shader module", code: shader });
}

const start = async () => {
    const gpu = navigator?.gpu;
    const adapter = await gpu?.requestAdapter();
    const device = await adapter?.requestDevice();
    if (!device) {
        console.log("no device");
        return;
    }
    device.addEventListener('uncapturederror', (event) => {
        console.error('WebGPU error:', event.error.message);
    });

    const canvas = document.querySelector('canvas');
    if (!canvas) {
        console.log("no canvas");
        return
    }
    const context = canvas.getContext('webgpu');
    if (!context) {
        console.log("no context");
        return
    }
    const format = gpu.getPreferredCanvasFormat()
    context.configure({ device, format });

    const module = snowflakeModule(device);

    const configBuffer = device.createBuffer({ label: "config buffer", size: 6 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    let rows = 256;
    let cols = 256;
    let numElements = rows * cols;




    const databufferDescriptor: GPUBufferDescriptor = {
        label: "data buffer",
        size: numElements * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    }
    const dataBufferA = device.createBuffer(databufferDescriptor);
    const dataBufferB = device.createBuffer(databufferDescriptor);

    const computePipelineDescriptor: GPUComputePipelineDescriptor = { compute: { module }, layout: "auto" }
    const computePipeline = device.createComputePipeline(computePipelineDescriptor);

    const renderPipelineDescriptor: GPURenderPipelineDescriptor = {
        vertex: { module },
        fragment: { module, targets: [{ format }] },
        layout: "auto"
    }
    const renderPipeline = device.createRenderPipeline(renderPipelineDescriptor);
    const bindGroupA = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries: [
            {
                binding: 0,
                resource: { buffer: configBuffer }
            },
            {
                binding: 1,
                resource: { buffer: dataBufferA }
            },
            {
                binding: 2,
                resource: { buffer: dataBufferB }
            }
        ]
    });
    const renderBindGroup = device.createBindGroup({
        layout: renderPipeline.getBindGroupLayout(0),
        entries: [
            {
                binding: 0,
                resource: { buffer: configBuffer }
            },
            {
                binding: 1,
                resource: { buffer: dataBufferA }
            },
            {
                binding: 2,
                resource: { buffer: dataBufferB }
            }
        ]
    });
    const bindGroupB = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries: [
            {
                binding: 0,
                resource: { buffer: configBuffer }
            },
            {
                binding: 1,
                resource: { buffer: dataBufferB }
            },
            {
                binding: 2,
                resource: { buffer: dataBufferA }
            }
        ]
    });
    let presets = [
        {
            alpha: 2.0,
            beta: .9,
            gamma: 0.001,
            iters: 31,
            scale: 2.0 / Math.sqrt(3) / rows,
        },
        {
            alpha: 1.62,
            beta: .528,
            gamma: 0.005,
            iters: 51,
            scale: 2.0 / Math.sqrt(3) / rows,
        },
        {
            alpha: 0.94,
            beta: .827,
            gamma: 0.012,
            iters: 9,
            scale: 2.0 / Math.sqrt(3) / rows,
        },
        {
            alpha: 1.62,
            beta: .522,
            gamma: 0.004,
            iters: 256,
            scale: 2.0 / Math.sqrt(3) / rows,
        },
        {
            alpha: 1.62,
            beta: .521,
            gamma: 0.,
            iters: 256,
            scale: 2.0 / Math.sqrt(3) / rows,
        }
    ]
    let stateObj = presets[PRESET]
    const render = async ({ alpha, beta, gamma, iters, scale }: { alpha: number, beta: number, gamma: number, scale: number, iters: number }) => {
        const dataInput = [];
        for (let i = 0; i < numElements; i++) {
            dataInput.push(beta);
        }
        dataInput[(rows / 2 - 1) * cols + cols / 2 - 1] = 1.0;
        device.queue.writeBuffer(configBuffer, 0, new Float32Array([alpha, beta, gamma, scale]));
        device.queue.writeBuffer(configBuffer, 4 * 4, new Uint32Array([rows, cols]));
        const dataArray = new Float32Array(dataInput);
        device.queue.writeBuffer(dataBufferA, 0, dataArray);

        const encoder = device.createCommandEncoder({ label: "enc" });
        const renderPassDescriptor: GPURenderPassDescriptor = {
            label: 'our basic canvas renderPass',
            colorAttachments: [
                {
                    view: context.getCurrentTexture().createView(),
                    clearValue: [0.0, 0.0, 0.0, 1],
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        };
        const pass = encoder.beginComputePass();
        for (let i = 0; i < iters; i++) {
            pass.setPipeline(computePipeline)
            pass.setBindGroup(0, bindGroupA);
            pass.dispatchWorkgroups(rows / 8, cols / 8);
            pass.setBindGroup(0, bindGroupB);
            pass.dispatchWorkgroups(rows / 8, cols / 8);
        }
        pass.end()
        const renderPass = encoder.beginRenderPass(renderPassDescriptor);
        renderPass.setPipeline(renderPipeline);
        renderPass.setBindGroup(0, renderBindGroup);
        renderPass.draw(18 * numElements);
        renderPass.end();
        const buffer = encoder.finish();
        device.queue.submit([buffer]);
    };
    const addListener = ((v: keyof State, parseFunc: (arg0: string) => any) => {
        const element = document.getElementById(v)
        if (!element) {
            return
        }
        element.addEventListener("change", (x) => {
            stateObj[v] = parseFunc((x.target as HTMLInputElement).value);
            render(stateObj);
        });
        (element as HTMLInputElement).value = String(stateObj[v]);
    });
    addListener("alpha", parseFloat);
    addListener("beta", parseFloat);
    addListener("gamma", parseFloat);
    addListener("iters", parseInt);
    render(stateObj);
};

(async () => {
    await start();
    return;
})();
