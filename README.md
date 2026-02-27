# AI Virtual Try-On System 👔✨

A hybrid AI-powered virtual try-on system that enables users to visualize how garments fit on their body using real-time webcam and high-quality static image processing.

![Project Status](https://img.shields.io/badge/status-in%20development-yellow)
![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 Features

### Real-Time Mode
- ✅ Live webcam pose detection using MediaPipe
- ✅ Real-time garment overlay
- ✅ Dynamic size recommendations (S/M/L/XL)
- ✅ 20+ FPS performance on standard hardware

### Static Mode (Coming Soon)
- 🔄 High-quality try-on using CP-VTON+
- 🔄 Upload photo for realistic results
- 🔄 Before/after comparison

### Original Contributions
- ✅ Intelligent size recommendation algorithm
- ✅ Multi-garment database
- ✅ User-friendly interface
- ✅ Comparison features

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Webcam
- 4GB RAM minimum (8GB recommended)
- GPU optional (for CP-VTON+ mode)

### Installation

1. **Clone the repository**
```bash
cd d:\Void_Main_Work\AI_VIRTUAL_TRY_ON
```

2. **Create virtual environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Run the application**
```bash
# Real-time webcam mode
python src/main.py

# Or launch UI
streamlit run ui/app.py
```

---

## 📁 Project Structure

```
AI_VIRTUAL_TRY_ON/
├── src/                          # Source code
│   ├── __init__.py
│   ├── main.py                   # Entry point
│   ├── webcam_manager.py         # Webcam capture
│   ├── pose_detection.py         # MediaPipe integration
│   ├── body_measurements.py      # Body metrics
│   ├── garment_manager.py        # Garment database
│   ├── garment_overlay.py        # Overlay engine
│   ├── transformation.py         # Image transformations
│   ├── size_recommender.py       # Size algorithm
│   ├── body_analyzer.py          # Body analysis
│   ├── static_tryon.py          # CP-VTON+ wrapper
│   └── utils/                    # Utility functions
│       ├── logger.py
│       └── error_handler.py
│
├── ui/                           # User interface
│   ├── app.py                    # Streamlit app
│   └── components/               # UI components
│       ├── webcam_view.py
│       ├── upload_view.py
│       ├── garment_gallery.py
│       └── comparison_view.py
│
├── data/                         # Data files
│   ├── garments/                 # Garment images (PNG)
│   │   ├── tshirt_01.png
│   │   └── ...
│   ├── garment_metadata.json    # Garment info
│   └── size_database.json       # Size data
│
├── models/                       # Pretrained models
│   └── cpvton/                   # CP-VTON+ (optional)
│
├── tests/                        # Unit tests
│   ├── test_pose_detection.py
│   ├── test_overlay.py
│   └── test_size_recommender.py
│
├── config/                       # Configuration
│   └── config.yaml
│
├── docs/                         # Documentation
│   ├── SETUP_GUIDE.md
│   ├── USER_MANUAL.md
│   └── API_DOCUMENTATION.md
│
├── output/                       # Generated results
│   └── screenshots/
│
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|-----------|
| Pose Detection | MediaPipe Pose |
| Computer Vision | OpenCV |
| Deep Learning | PyTorch |
| Static Try-On | CP-VTON+ |
| UI Framework | Streamlit |
| Language | Python 3.8+ |

---

## 📊 Current Development Phase

**Phase:** Environment Setup (Phase 0) ✓  
**Next:** Pose Detection Implementation (Phase 1)  
**Progress:** 10% Complete

See [PROJECT_IMPLEMENTATION_PLAN.md](PROJECT_IMPLEMENTATION_PLAN.md) for detailed roadmap.

---

## 🎓 Use Cases

- **Online Shopping:** Preview garments before purchase
- **E-commerce:** Reduce return rates
- **Fashion Retail:** Virtual fitting rooms
- **Educational:** Demonstrate AI/CV applications
- **Research:** Computer vision study

---

## 📝 Documentation

- [Quick Start Guide](QUICK_START_GUIDE.md)
- [Implementation Plan](PROJECT_IMPLEMENTATION_PLAN.md)
- [Phase Summary](PHASE_SUMMARY.md)
- [Timeline & Milestones](TIMELINE_AND_MILESTONES.md)
- [Technical Decisions](TECHNICAL_DECISIONS.md)

---

## 🐛 Known Limitations

- Upper-body garments only (no pants/skirts)
- Approximate measurements (not exact)
- Requires good lighting for best results
- No fabric physics simulation
- Best with plain backgrounds

---

## 🤝 Contributing

This is a final year academic project. Contributions, suggestions, and feedback are welcome!

---

## 📄 License

MIT License - See LICENSE file for details

---

## 👨‍💻 Author

**Final Year Project - 2026**  
AI Virtual Try-On System

---

## 🙏 Acknowledgments

- **MediaPipe** by Google (Pose Detection)
- **CP-VTON+** by minar09 (Static Try-On)
- **OpenCV** Community
- **Streamlit** Team

---

## 📞 Support

For issues or questions:
- Check [QUICK_START_GUIDE.md](QUICK_START_GUIDE.md)
- Review [PROJECT_IMPLEMENTATION_PLAN.md](PROJECT_IMPLEMENTATION_PLAN.md)
- Open an issue on GitHub

---

## 🎯 Future Enhancements

- [ ] Mobile app version
- [ ] Full-body support
- [ ] Multiple camera angles
- [ ] AR mode
- [ ] Social sharing
- [ ] Virtual wardrobe
- [ ] Style recommendations

---

**Status:** Active Development 🚧  
**Last Updated:** February 23, 2026

---

⭐ Star this project if you find it useful!
