## Iteration-level scheduling

Orca (OSDI 2022) showed that scheduling once per model step, instead of once per batch, lets finished requests leave and new ones join right away. This is what most serving systems now call continuous batching.

## A token budget per step

A step costs roughly a fixed amount plus a little per token processed. A step that prefills a 3000-token prompt takes far longer than a decode step, and every decoding request waits for it. Sarathi-Serve (2024) splits prompts into chunks so every step stays within a token budget, which keeps the time between tokens steady.