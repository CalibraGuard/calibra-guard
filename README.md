# CalibraGuard

### Label-Free Calibration Drift Detection and Monitoring for Machine Learning Models

CalibraGuard is a research-driven monitoring framework designed to investigate and detect harmful calibration deterioration in deployed machine learning classifiers without requiring continuous access to ground-truth labels.

## Problem Statement

Machine learning models deployed in real-world environments can experience distribution shifts that affect their predictive reliability. A model may continue producing high-confidence predictions even when its actual correctness deteriorates.

Traditional calibration metrics such as Expected Calibration Error (ECE) require ground-truth labels, which may not be immediately available in deployed environments.

CalibraGuard investigates label-free reliability estimation and sequential statistical monitoring to identify potentially harmful calibration changes.

## Objectives

- Establish baseline calibration profiles for deployed classifiers.
- Monitor confidence, prediction and feature statistics.
- Investigate label-free correctness estimation.
- Estimate potential overconfidence deterioration.
- Develop sequential statistical detection methods.
- Evaluate detection performance using separate ground-truth evaluation data.
- Support continuous image ingestion through APIs, cameras and benchmark replay.

## Initial Research Setup

| Component | Initial choice |
|---|---|
| Domain | Image classification |
| Baseline model | ResNet-18 |
| Baseline dataset | CIFAR-10 |
| Controlled shift benchmark | CIFAR-10-C |
| Advanced validation | WILDS |
| Deep learning | PyTorch |
| API | FastAPI |
| Image capture | OpenCV |
| Dashboard | Streamlit |

## System Architecture

1. Data ingestion
2. Model inference
3. Reference profiling
4. Label-free reliability estimation
5. Sequential statistical monitoring
6. Alert generation
7. Independent evaluation

## Research Principles

- Target ground-truth labels must remain isolated from the production monitoring path.
- Estimated correctness must not be presented as actual accuracy.
- Distribution shift and calibration deterioration must be evaluated separately.
- Statistical guarantees must be supported by explicit assumptions and mathematical validation.

## Development Status

**Stage:** Initial project foundation.

The implementation, experiments and research methodology are under active development. No detection guarantees are claimed at this stage.

## Collaboration

CalibraGuard is developed collaboratively by Kush Gohel and Prami Shah under the CalibraGuard GitHub Organization.

## License

MIT License.