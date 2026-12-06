export type Launch = { image: string; entrypoint: string | null; args: string[]; env: Record<string, string>; port: number; shm: string | null;
  prepare?: { at: string; args: string[]; verifyArgs?: string[]; gpu?: boolean; sizeGb?: number }; resources?: { memoryBytes?: number; memorySwapBytes?: number; memlockUnlimited?: boolean; ipcLock?: boolean };
  weights: Weights | Weights[]; config: { at: string; text: string } | null; ctx: number; seqs: number; vision: boolean; backend?: string | null; cards?: number };
export type Weights = { repo: string; revision: string; at: string; layout?: string; files?: string | string[] | null };
export type Proof = { at: string; on: string; gpu?: string | null; gates: string; tps: number | null; prefill?: number | null; proxy?: string; legacy?: boolean };
export type Recipe = { key?: string; model: string; weights: string; engine: string; card: string; proof: Proof[]; launch: Launch };
/** One model on a setup: its default recipe, the fastest measured, the longest context, and every recipe best first (recipe keys). */
export type ModelPick = { model: string; default: string; fastest: string | null; longest: string; recipes: string[] };
export type Setup = { cards: number; machines: number; label: string; vram_gb: number; picks: string[]; more: string[]; models: ModelPick[] };
export type Card = { name: string; vendor: string; backend: string; vram_gb: number; bandwidth_gb_s: number | null; picks: string[]; more?: string[]; models?: ModelPick[]; setups?: Setup[] };
export type Catalog = { schema: string; cards: Record<string, Card>; recipes: Record<string, Recipe>; models: Record<string, unknown> };
export declare const URL: string;
export declare function catalog(url?: string): Promise<Catalog>;
export declare function detect(cat: Catalog, gpu: string, vram?: number): string | null;
export declare function pick(q: { gpu: string; vram?: number; model?: string; all?: false }, cat?: Catalog): Promise<Recipe | null>;
export declare function pick(q: { gpu: string; vram?: number; model?: string; all: true }, cat?: Catalog): Promise<Recipe[]>;
export declare function steps(r: Recipe): { title: string; code: string }[];
export declare function command(r: Recipe): string;
