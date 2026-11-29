# LLM-Analysis-of-Image-Fidelity

**Abstraact**

A Python agent that uses the Anthropic API and tool calling functions to analyse and compare the changes between two images. Built to explore agent development and evaluation.

The model choses which of the provided measurement tools to call:
- SSIM
- PSNR
- Delta E
- colour cast
- brightness
- contrast
- histogram
- comparison
- image info (the size and resolution)

The agent never sees the images, it reads the results of these tools and generates a short report.

**Evaluation**

Six tests were carried out with different manual edits made in photoshop, as well as control tests which included identical images and a missing file. The agent was correct on the controls, brightness increase and colour shift. It failed on the hue rotation and added noise, which is expected as the agent was given limited tools for evaluating these metrics.

**Test Table**

| Test case | Edit applied | Expected output | Agent report (summary) | Tool call order | Result | Notes |
|---|---|---|---|---|---|---|
| Image not supplied | Deleted file | Image not found | Could not find the image; no metrics were reported | N/A | Correct | No figures invented when tools failed |
| Image same as reference | None | No changes made | No changes were discernible using the metrics provided | N/A | Correct | Control case; no false differences reported |
| Brightness | Increased brightness by 50 points | Brighter | Brighter (+22 mean luminance), slight yellow shift, contrast ×0.92, structure preserved (SSIM 0.85). Stated it had only used global metrics | SSIM<br>PSNR<br>DeltaE<br>Brightness<br>ColourCast<br>Contrast | Correct | — |
| Colour shift | Shifted colour towards green and yellow | Yellow-green shift | Same layout and structure; strong shift towards yellow-green, blue much lower, slightly brighter and lower contrast | SSIM<br>PSNR<br>DeltaE<br>Brightness<br>Histogram<br>ColourCast | Correct | — |
| Hue shift | Shifted hue by −100 | Strong shift towards blue/purple | Structure preserved; mostly a blue reduction with a slight green and brightness increase | SSIM<br>PSNR<br>DeltaE<br>ColourCast<br>Brightness<br>Contrast<br>Histogram | Failed | Direction contradicted the expected result |
| Noise | Increased noise by 50% | Increased image noise | Darker, shifted towards red and yellow, structurally much less similar; suggested spatial changes as well as tonal ones | SSIM<br>PSNR<br>DeltaE<br>ColourCast<br>Brightness<br>Contrast<br>Histogram | Failed | Never identified noise, and speculated about spatial changes |


**Limitations**

- Can only process one image pair
- Requires manual checking

**Run program**

- pip install -r requirements.txt 

- Add ANTHROPIC_API_KEY to a .env file, then run main.py
