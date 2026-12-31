# Ghép giọng ElevenLabs vào VieNeu khi làm video

Một lần gọi `POST /v1/audio/speech` trả về một file, trong đó câu gắn giọng ElevenLabs do ElevenLabs đọc, câu khác do VieNeu đọc:

```text
[voice=Quỳnh Anh] Đêm ba mươi Tết, cả nhà quây quần bên bếp lửa.
[voice=Bà Thơm-emotions] [whispers] Cháu về rồi đấy à? [reset]
```

Header `X-VieNeu-Studio` bật giọng ElevenLabs cho lời gọi đó. Khóa `Authorization` vẫn như cũ:

```bash
curl -sS https://tts.falevon.com/v1/audio/speech \
  -H "Authorization: Bearer $VIENEU_API_KEY" -H "X-VieNeu-Studio: $VIENEU_STUDIO_KEY" \
  -H "Content-Type: application/json" \
  -d '{"voice":"Quỳnh Anh","input":"Có tiếng gõ cửa. [voice=Bà Thơm-emotions] Ai đấy?"}' -o canh-1.wav
```

Kết quả có header `X-VieNeu-ElevenLabs-Parts` cho biết bao nhiêu đoạn do ElevenLabs đọc.

## Ai dùng được

Chỉ lời gọi có header `X-VieNeu-Studio` đúng khóa mới thấy và dùng được giọng ElevenLabs. Không có header, server chạy y như trước: các giọng này không có trong `GET /v1/voices` và bị trả lỗi `400 unknown voice`. Header sai khóa bị trả `401`. Lý do: các gói ElevenLabs từ Free đến Pro không cho cung cấp giọng của họ tới người dùng cuối của một dịch vụ khác. Đừng đặt khóa này vào Falevon hay trang web công khai.

Gói Free của ElevenLabs chỉ dùng phi thương mại. Không dùng audio ElevenLabs làm giọng mẫu (`POST /v1/voices`) hay dữ liệu train cho VieNeu.

## Cài đặt

1. Thêm vào `.env` trên máy chạy server:

   ```bash
   ELEVENLABS_API_KEY=...            # nên tạo khóa chỉ có quyền Text to Speech
   VIENEU_STUDIO_KEY=...             # tự đặt, phải khác VIENEU_API_KEY
   VIENEU_ELEVENLABS_MONTHLY_CHARS=40000
   ```

2. Tạo `elevenlabs_voices.json` ở thư mục gốc của repo, lưu dạng UTF-8. `voice_id` là mã của giọng **đã lưu** trong tài khoản, không phải mã bản nghe thử của Voice Design:

   ```json
   {
     "Thảo Vy-emotions": "voice_id",
     "Bà Thơm-emotions": {"voice_id": "voice_id", "gender": "female", "description": "72 tuổi, miền Bắc", "stability": 0.5}
   }
   ```

3. Khởi động lại server. Log có dòng `ElevenLabs voices: ...`; nếu thiếu cài đặt, log nói rõ thiếu gì và VieNeu vẫn chạy bình thường.

## Cảm xúc và tag

- Tag của ElevenLabs như `[whispers]`, `[sad]`, `[angry]` viết thẳng vào câu. `[cười]`, `[thở dài]`, `[hắng giọng]` được đổi sang tag tương ứng.
- `speed`, `pitch`, `volume` dùng được như giọng VieNeu. `effort` từ 1 trở lên thành `[shouting]`.
- Âm lượng mỗi câu được kéo về gần mức của VieNeu, tối đa 6 dB, để câu thì thầm vẫn nhỏ hơn câu hét.

## Chi phí

- Câu đã đọc được lưu ở `~/.cache/vieneu/elevenlabs` (đổi bằng `VIENEU_ELEVENLABS_DIR`). Đọc lại đúng câu đó với đúng giọng đó không tốn thêm.
- Mỗi tháng gửi tối đa `VIENEU_ELEVENLABS_MONTHLY_CHARS` ký tự, tính cả tag. Lời gọi vượt mức bị trả lỗi `402` trước khi gửi bất kỳ câu nào.
- `GET /v1/elevenlabs/usage` (kèm header) cho biết đã dùng bao nhiêu. Số này do server tự đếm, chỉ gồm những gì gửi qua server. App monitor trên máy chạy server có trang ElevenLabs hiện số này, danh sách giọng và các lời gọi gần nhất.
- Model mặc định là `eleven_v4`; đổi bằng `VIENEU_ELEVENLABS_MODEL`.

Nên gửi từng cảnh thay vì cả chương: server lấy xong mọi câu ElevenLabs rồi mới trả tiếng đầu tiên, nên đoạn quá dài có thể bị đường truyền ngắt vì chờ lâu. Gửi lại thì các câu đã lấy được không tốn tiền lần nữa.
