# LLM-Analysis-of-Image-Fidelity

A Python agent that uses the Anthropic API and tool calling functions to analyse and compare the changes between two images. Built to explore agent development and evaluation.

The model choses which of the provided measurement tools to call:
SSIM
PSNR
Delta E
colour cast
brightness
contrast
histogram
comparison
image info (the size and resolution)

The agent never sees the images, it reads the results of these tools and generates a short report.

**Evaluation**
Six tests were carried out with different manual edits, where I know the correct answer, as well as a control for an identical image and missing file. The agent was correct on the controls, brightness change edit and colour shift. It failed on the hue rotation and added noise, which is expected as the agent was given limited tools for evaluating these metrics.

**Limitations**
Can only process one image pair
Requires manual checking

**Run program**
pip install -r requirements.txt 

Add ANTHROPIC_API_KEY to a .env file, then run main.py
