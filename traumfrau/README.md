# Traumfrau-Turnier

10 Runden mit je 5 neuen Gesichtern, danach K.-o.-Turnier der 10 Siegerinnen und ein Morph aus allen zehn.

- `index.html`: Oberfläche. Lokal starten: `python3 -m http.server`, dann `http://localhost:8000`.
- `engine.js`: Lernmodell (bayessche Wahl mit Thompson-Sampling), Turnierbaum, Morphing.
- `faces/`, `faces.json`, `triangles.json`: Bildpool mit Merkmalen `v` (Lernen), `t` (Anzeige) und Landmarken `p` (Morph).
- `tools/`: erzeugt den Bildpool neu.

Die Gesichter sind computergeneriert (StyleGAN2-ADA, FFHQ, © NVIDIA). Die NVIDIA Source Code License erlaubt das
Modell und davon abgeleitete Werke nur nichtkommerziell, das heisst für Forschung und Evaluation. Für ein
kommerzielles Produkt braucht es einen anderen Bildpool.
