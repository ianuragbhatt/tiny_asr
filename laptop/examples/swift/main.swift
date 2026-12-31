import CTinyASR
import Foundation
func now() -> Double { ProcessInfo.processInfo.systemUptime }
func pcm(_ f: String) -> [Float] { let d = try! Data(contentsOf: URL(fileURLWithPath: f)); return d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
var err = [CChar](repeating: 0, count: 512)
let t0 = now()
var models: [String: OpaquePointer] = [:]
for (l, f) in [("en", "en-ru-uk.tzf"), ("hi", "hi-mr-ur.tzf"), ("ar", "ar.tzf")] {
  guard let m = tinyasr_load_file(f, "silero_vad.onnx", &err, err.count) else { fatalError(String(cString: err)) }
  tinyasr_set_threads(m, 4); models[l] = m
}
let lidData = try! Data(contentsOf: URL(fileURLWithPath: "tinylid.bin")), vad = try! Data(contentsOf: URL(fileURLWithPath: "silero_vad.onnx"))
let lid = lidData.withUnsafeBytes { tinylid_load($0.bindMemory(to: UInt8.self).baseAddress, lidData.count) }
_ = vad.withUnsafeBytes { tinylid_set_vad(lid, $0.bindMemory(to: UInt8.self).baseAddress, vad.count) }
print("load 3 models + language detector:", String(format: "%.2f s", now() - t0), "engine version", tinyasr_version())
for l in ["en", "hi", "ar"] {
  let audio = [Float](repeating: 0, count: 8000) + pcm("\(l).f32")
  var code = [CChar](repeating: 0, count: 32); var p: Float = 0
  _ = tinylid_detect(lid, audio, audio.count, "hi,en,ar", &code, code.count, &p)
  let t = now(), f = tinyasr_file_new(models[String(cString: code)], code, 4, &err, err.count)
  tinyasr_file_push(f, audio, audio.count); tinyasr_file_finish(f)
  var text = ""
  while let j = tinyasr_file_next(f) { for w in try! JSONSerialization.jsonObject(with: Data(String(cString: j).utf8)) as! [[String: Any]] { text += (w["join"] != nil ? "" : " ") + (w["text"] as! String) } }
  tinyasr_file_free(f)
  print(l, "-> detected", String(cString: code), String(format: "%.2f", p), String(format: "%.0f ms", (now() - t) * 1000), text)
}
