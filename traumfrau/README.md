# Traumfrau-Turnier

15 Runden mit je 5 neuen Gesichtern, pro Runde keine, eine oder zwei Favoritinnen. Danach K.-o.-Turnier, Top 5 und ein
Morph aus allen Favoritinnen, alles als Bild speicherbar.

- `index.html`: Oberfläche. Lokal starten: `python3 -m http.server`, dann `http://localhost:8000`.
- `engine.js`: Lernmodell (bayessche Wahl mit Thompson-Sampling), Turnierbaum, Morphing.
- `faces/`, `faces.json`, `triangles.json`: Bildpool, je 2×2 Gesichter pro Bogen, mit Merkmalen `v` (Lernen), `t` (Anzeige) und Landmarken `p` (Morph).
- `tools/build_faces.py`: erweitert den Bildpool, `tools/reject.txt` hält die Sichtkontrolle fest.

Die Gesichter sind computergeneriert (StyleGAN2-ADA, FFHQ, © NVIDIA). Die NVIDIA Source Code License erlaubt das
Modell und davon abgeleitete Werke nur nichtkommerziell, das heisst für Forschung und Evaluation. Für ein
kommerzielles Produkt braucht es einen anderen Bildpool.
