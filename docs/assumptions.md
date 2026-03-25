# Assumptions and Limitations

## Assumptions

1. **LLM interface**: The Ego2WebJudge framework is implemented as a structured pipeline
   with pluggable LLM backends. We provide a mock LLM for testing and a protocol for
   real LLM integration. No actual API calls are made.

2. **Video representation**: Videos are represented as metadata (path, frame count,
   captions, timestamps) rather than actual pixel data. The framework processes
   video profiles (structured captions) as described in the paper.

3. **Screenshot representation**: Screenshots are referenced by path/URL rather than
   embedded as images. The judge pipeline processes screenshot metadata.

4. **Website pool**: We include the paper's mentioned websites (Amazon, YouTube,
   Wikipedia, Google Maps, eBay, Walmart, etc.) as a predefined pool.

5. **Relevance threshold**: The key screenshot selection uses threshold δ on a
   1-5 scale. We default to δ=3 as a reasonable midpoint (paper does not specify exact value).

6. **Task categories**: 5 categories from Figure 4: E-Commerce (50.3%),
   Media Retrieval (24.1%), Knowledge Lookup (17.0%), Local/Maps (6.0%), Others (2.6%).

## Known Limitations

1. **No live browser**: No Playwright/Selenium integration for actual web interaction.
2. **No video processing**: No frame extraction or visual captioning from real videos.
3. **No LLM API calls**: Judge stages use a pluggable interface; mock provided.
4. **No Ego4D data**: The 500 video-instruction pairs from the real benchmark are not included.
5. **Simulated judge**: The 3-stage evaluation pipeline logic is implemented but
   actual LLM scoring requires a real backend.
