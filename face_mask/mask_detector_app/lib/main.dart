import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

late List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        primaryColor: Colors.teal,
        scaffoldBackgroundColor: const Color(0xFF121212),
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            const Icon(Icons.health_and_safety_outlined, size: 100, color: Colors.tealAccent),
            const SizedBox(height: 24),
            const Text("Face Mask Detector", style: TextStyle(fontSize: 32, fontWeight: FontWeight.bold)),
            const SizedBox(height: 48),
            ElevatedButton.icon(
              style: ElevatedButton.styleFrom(
                backgroundColor: Colors.teal,
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 16),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(30)),
              ),
              icon: const Icon(Icons.camera_alt_rounded, size: 24),
              label: const Text("Open Camera", style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
              onPressed: () {
                Navigator.push(context, MaterialPageRoute(builder: (context) => const FaceMaskDetector()));
              },
            ),
          ],
        ),
      ),
    );
  }
}

class FaceMaskDetector extends StatefulWidget {
  const FaceMaskDetector({super.key});

  @override
  State<FaceMaskDetector> createState() => _FaceMaskDetectorState();
}

class _FaceMaskDetectorState extends State<FaceMaskDetector> {
  CameraController? _cameraController;
  late FaceDetector _faceDetector;
  Interpreter? _interpreter;
  
  bool _isProcessing = false;
  String _resultText = "Face Not Found";
  Color _resultColor = Colors.orange;
  
  @override
  void initState() {
    super.initState();
    _initModel();
    _initFaceDetector();
    _initCamera();
  }

  Future<void> _initModel() async {
    try {
      _interpreter = await Interpreter.fromAsset('assets/mask_model.tflite');
      print("মডেল সফলভাবে লোড হয়েছে!");
    } catch (e) {
      print("মডেল লোড এরর: $e");
    }
  }

  void _initFaceDetector() {
    _faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.fast,
      ),
    );
  }

  void _initCamera() {
    final camera = cameras.firstWhere(
      (camera) => camera.lensDirection == CameraLensDirection.front,
      orElse: () => cameras.first,
    );

    _cameraController = CameraController(
      camera,
      ResolutionPreset.low,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    _cameraController!.initialize().then((_) {
      if (!mounted) return;
      setState(() {});
      _cameraController!.startImageStream((CameraImage image) {
        if (!_isProcessing) {
          _processImage(image, camera);
        }
      });
    });
  }

  // অ্যান্ড্রয়েড ফ্রন্ট ক্যামেরার জন্য একদম ফুল ও নিখুঁত ইমেজ কনভার্সন মেথড
  InputImage? _convertCameraImage(CameraImage image, CameraDescription camera) {
    try {
      final sensorOrientation = camera.sensorOrientation;
      InputImageRotation? rotation;
      
      // ফ্রন্ট ক্যামেরার বাঁকা ফ্রেম সোজা করার রিয়েল ওএমএইচ লজিক
      if (Platform.isAndroid) {
        var rotations = {
          0: InputImageRotation.rotation0deg,
          90: InputImageRotation.rotation90deg,
          180: InputImageRotation.rotation180deg,
          270: InputImageRotation.rotation270deg,
        };
        rotation = rotations[sensorOrientation];
      }
      rotation ??= InputImageRotation.rotation0deg;

      final format = InputImageFormatValue.fromRawValue(image.format.raw);
      if (format == null) return null;

      final WriteBuffer allBytes = WriteBuffer();
      for (final Plane plane in image.planes) {
        allBytes.putUint8List(plane.bytes);
      }
      final bytes = allBytes.done().buffer.asUint8List();

      return InputImage.fromBytes(
        bytes: bytes,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: format,
          bytesPerRow: image.planes[0].bytesPerRow,
        ),
      );
    } catch (e) {
      print("কনভার্সন এরর: $e");
      return null;
    }
  }

  Future<void> _processImage(CameraImage image, CameraDescription camera) async {
    _isProcessing = true;

    try {
      final inputImage = _convertCameraImage(image, camera);
      if (inputImage == null) {
        _isProcessing = false;
        return;
      }

      final faces = await _faceDetector.processImage(inputImage);

      if (faces.isEmpty) {
        setState(() {
          _resultText = "Face Not Found";
          _resultColor = Colors.orange;
        });
      } else {
        // মুখ পাওয়া গেছে! এবার YOLO মডেল রান হবে
        await _runMaskClassification(image);
      }
    } catch (e) {
      print("লুপ এরর: $e");
    } {
      _isProcessing = false;
    }
  }

  Future<void> _runMaskClassification(CameraImage image) async {
    if (_interpreter == null) return;

    try {
      var input = List.generate(1, (i) => List.generate(224, (j) => List.generate(224, (k) => List.generate(3, (l) => 0.0))));
      var yPlane = image.planes[0].bytes;
      
      int width = image.width;
      int height = image.height;

      for (int y = 0; y < 224; y++) {
        for (int x = 0; x < 224; x++) {
          int yX = (x * width / 224).round();
          int yY = (y * height / 224).round();
          int index = yY * width + yX;

          if (index < yPlane.length) {
            double normalizedValue = yPlane[index] / 255.0;
            input[0][y][x][0] = normalizedValue;
            input[0][y][x][1] = normalizedValue;
            input[0][y][x][2] = normalizedValue;
          }
        }
      }

      var output = List.generate(1, (i) => List.filled(2, 0.0));
      _interpreter!.run(input, output);

      double withMaskScore = output[0][0];
      double withoutMaskScore = output[0][1];

      setState(() {
        if (withMaskScore > withoutMaskScore) {
          _resultText = "Mask";
          _resultColor = Colors.green;
        } else {
          _resultText = "No Mask";
          _resultColor = Colors.red;
        }
      });
    } catch (e) {
      print("মডেল এক্সিকিউশন এরর: $e");
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator(color: Colors.teal)));
    }

    return Scaffold(
      appBar: AppBar(title: const Text('Live Detector'), backgroundColor: Colors.teal),
      body: Stack(
        alignment: Alignment.center,
        children: [
          SizedBox(width: double.infinity, height: double.infinity, child: CameraPreview(_cameraController!)),
          Positioned(
            bottom: 60,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 40, vertical: 15),
              decoration: BoxDecoration(
                color: Colors.black87,
                borderRadius: BorderRadius.circular(30),
                border: Border.all(color: _resultColor, width: 3),
              ),
              child: Text(
                _resultText,
                style: TextStyle(color: _resultColor, fontSize: 28, fontWeight: FontWeight.bold),
              ),
            ),
          )
        ],
      ),
    );
  }
}
