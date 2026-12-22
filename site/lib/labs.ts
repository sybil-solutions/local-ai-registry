/*
MIT License

Copyright (c) 2023 LobeHub

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

{
  "qwen": "@lobehub/icons-static-svg 1.107.0 / qwen-color.svg",
  "gemma": "@lobehub/icons-static-svg 1.107.0 / deepmind-color.svg",
  "lfm": "@lobehub/icons-static-svg 1.107.0 / liquid.svg",
  "ornith": "https://huggingface.co/ornith-ai",
  "inkling": "https://huggingface.co/thinkingmachines",
  "flint": "https://huggingface.co/RecursiveSI",
  "granite": "@lobehub/icons-static-svg 1.107.0 / ibm.svg",
  "nanbeige": "https://huggingface.co/Nanbeige",
  "nemotron": "@lobehub/icons-static-svg 1.107.0 / nvidia-color.svg",
  "glm": "@lobehub/icons-static-svg 1.107.0 / zai.svg",
  "deepseek": "@lobehub/icons-static-svg 1.107.0 / deepseek-color.svg",
  "muse": "@lobehub/icons-static-svg 1.107.0 / meta-color.svg",
  "laguna": "@lobehub/icons-static-svg 1.107.0 / poolside-color.svg",
  "hunyuan": "@lobehub/icons-static-svg 1.107.0 / hunyuan-color.svg",
  "ling": "https://huggingface.co/inclusionAI",
  "mimo": "@lobehub/icons-static-svg 1.107.0 / xiaomimimo.svg",
  "step": "@lobehub/icons-static-svg 1.107.0 / stepfun-color.svg",
  "mistral": "@lobehub/icons-static-svg 1.107.0 / mistral-color.svg",
  "prism": "https://huggingface.co/prism-ml",
  "nous": "@lobehub/icons-static-svg 1.107.0 / nousresearch.svg",
  "cyankiwi": "https://huggingface.co/cyankiwi",
  "ukisai": "https://huggingface.co/ukisai",
  "groot": "https://huggingface.co/GrootTeam",
  "quaedra": "https://huggingface.co/quaedra",
  "os": "https://huggingface.co/OS-Software",
  "atomic": "https://huggingface.co/AtomicChat",
  "loyal": "https://huggingface.co/LoyalAI"
}
*/
export const labs: Record<string, [string, string]> = {
  qwen: ["Alibaba", "svg"],
  gemma: ["Google DeepMind", "svg"],
  lfm: ["Liquid AI", "svg"],
  ornith: ["Ornith", "webp"],
  inkling: ["Thinking Machines", "webp"],
  flint: ["Recursive", "webp"],
  granite: ["IBM", "svg"],
  nanbeige: ["Nanbeige", "webp"],
  nemotron: ["NVIDIA", "svg"],
  glm: ["Z.ai", "svg"],
  deepseek: ["DeepSeek", "svg"],
  muse: ["Meta", "svg"],
  laguna: ["Poolside", "svg"],
  hunyuan: ["Tencent", "svg"],
  ling: ["inclusionAI", "webp"],
  mimo: ["Xiaomi", "svg"],
  step: ["StepFun", "svg"],
  mistral: ["Mistral AI", "svg"],
  prism: ["PrismML", "webp"],
  nous: ["Nous Research", "svg"],
  cyankiwi: ["cyankiwi", "webp"],
  ukisai: ["UkisAI", "webp"],
  groot: ["GrootTeam", "webp"],
  quaedra: ["Quaedra", "webp"],
  os: ["OS-Software", "webp"],
  atomic: ["AtomicChat", "webp"],
  loyal: ["LoyalAI", "webp"],
};
const publishers: Record<string, string> = {
  "swift-1.5-qwen3.8-27b": "ukisai",
  "groot-19b-a3b": "groot",
  "welp-35b-a3b": "quaedra",
  "bonsai-2-9b": "prism",
  "bonsai-2-27b": "prism",
  "bonsai-2.5-27b": "prism",
  "offrail-27b": "os",
  "inkling-2-mini-uncensored": "atomic",
  "arete-27b": "nous",
  "underdog-saluki-27b-1.0": "loyal",
  "diffusiongemma-26b-a4b-it-awq-int4": "cyankiwi",
  "gemma-4-12b-it-awq-int4": "cyankiwi",
  "qwen3.8-27b-awq-bf16-int4": "cyankiwi",
  "qwen3.8-27b-awq-fp8": "cyankiwi",
};
const communityAuthors: Record<string, string> = {
  "qwen3.5-4b-3d-coder": "ccore",
  "qwen3.5-9b-defiant-fable-heretic": "DavidAU",
  "qwen3.8-27b-pi": "bytkim",
  "hauhau-qwen3.6-35b-a3b": "HauhauCS",
  "l0xre-v2-27b-low": "YourHighnessLA",
};
const uses: Record<string, string> = {
  "lfm2.5-2.6b": "Quick chat on smaller devices",
  "ornith-1.5-35b-a3b": "Fast reasoning on a DGX Spark",
  "qwen3.8-27b": "Coding, long documents and chat",
  "gemma-4-26b-a4b": "Working with text and images",
  "qwen3.6-27b": "General chat and reasoning",
  "qwen3.6-35b-a3b": "Fast everyday answers",
  "qwen3.5-9b": "Quick answers and simple tool calls",
  "swift-1.5-qwen3.8-27b": "Long coding tasks",
  "inkling-2-mini": "Images and long conversations",
  "qwen4-35b-a3b": "Coding agents and tool calls",
  "lfm3-1.7b": "Tool calls on smaller devices",
  "lfm2.5-24b-a2b": "Fast chat and tool calls",
  "flint-40b-a2.5b": "Coding agents",
  "granite-4.2-3b": "Tool calls on smaller devices",
  "granite-4.2-8b": "Reasoning and tool use",
  "groot-19b-a3b": "Long conversations and tool use",
  "lfm3-vl-2b": "Image questions on smaller devices",
  "nanbeige4.2-3b": "Long tasks on smaller devices",
  "nemotron-3.5-bolt-e4b": "Quick chat and tool calls",
  "nemotron-3.5-lightning-30b-a3b": "Chat with very long context",
  "ornith-1.5-9b": "Lightweight reasoning",
  "welp-35b-a3b": "Long documents and chat",
  "bonsai-2-9b": "Compact chat and local agents",
  "gemma-4-12b": "Image questions and document analysis",
  "lfm2.5-8b-a1b": "Chat on smaller GPUs",
  "glm-5.3-flash": "Agents on workstation GPUs",
  "qwen3.8-flash-next": "Complex tasks on high-memory hardware",
  "deepseek-v4.1-flash": "Reasoning across multiple GPUs",
  "muse-glimmer-30b": "Long conversations",
  "nemotron-3.5-bolt-74b-a9b": "Agents, images and tool calls",
  "deepseek-v4-flash": "Long tasks across multiple devices",
  "diffusiongemma-26b-a4b-it-awq-int4": "Fast generation with 4-bit weights",
  "diffusiongemma-26b-a4b": "Parallel text generation",
  "gemma-4-12b-it-awq-int4": "Image questions and quick chat",
  "glm-5.2": "Reasoning across multiple devices",
  hy3: "Large-scale reasoning",
  "hy4-flash": "Long documents and images",
  "inkling-small": "Very long conversations",
  "laguna-s-2.1": "Coding agents",
  "leanstral-1.5-119b-a6b": "Formal proofs in Lean 4",
  "ling-3.0-flash": "Fast chat and tool use",
  "mimo-v2.5": "Text, images and audio",
  "mimo-v2.6-flash": "Coding and chat",
  "nemotron-labs-3-puzzle-75b-a9b": "Reasoning on a DGX Spark",
  "qwen3.8-27b-awq-bf16-int4": "Coding with 4-bit weights",
  "qwen3.8-27b-awq-fp8": "Coding with FP8 weights",
  "step-3.7-flash": "Multi-step reasoning",
  "step-5-preview": "Coding, images and video",
  "bonsai-2-27b": "Chat on consumer GPUs",
  "offrail-27b": "Chat on smaller GPUs",
  "inkling-2-mini-uncensored": "Long conversations",
  "l0xre-v2-27b-low": "Local chat with speculative decoding",
  "qwen3.5-4b-3d-coder": "Generating interactive 3D scenes",
  "qwen3.5-9b-defiant-fable-heretic": "Chat and creative writing",
  "arete-27b": "Research and everyday questions",
  "bonsai-2.5-27b": "Long tasks with local agents",
  "qwen3.8-27b-pi": "Coding with Pi",
  "underdog-saluki-27b-1.0": "Chat, reasoning and tool calls",
  "nanbeige4.3-33b": "Reasoning and long documents",
  "glm-5.3": "Complex tasks across multiple GPUs",
  "granite-4.2-30b": "Reasoning and tool calling",
  "inkling-2-small": "Running several agents at once",
  "nemochonk-flash": "Long tasks across multiple GPUs",
  "nemochonk-nano": "Long documents and reasoning",
  "hauhau-qwen3.6-35b-a3b": "Local chat and general tasks",
};

export function identity(id: string, family: string) {
  const lab = publishers[id] || family,
    author = communityAuthors[id];
  return {
    lab,
    publisher: author ? "Qwen · " + author : labs[lab]?.[0] || family,
    group: author ? "community" : lab,
    use: uses[id],
  };
}
