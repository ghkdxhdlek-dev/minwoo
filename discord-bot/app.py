import os
import sys
import random
import asyncio
import time
import aiohttp
import sqlite3
import collections
from datetime import datetime
from pathlib import Path
import discord
from discord.ext import commands
from discord import app_commands
from dotenv import load_dotenv
from gtts import gTTS
import yt_dlp
from urllib.parse import quote

load_dotenv(Path(__file__).with_name(".env"), encoding="utf-8-sig")

# ==============================================================================
# 💾 데이터베이스 초기화 (통화방 로그용)
# ==============================================================================
DB_FILE = "voice_logs.db"
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS voice_logs
                 (user_id INTEGER PRIMARY KEY, total_seconds INTEGER)''')
    conn.commit()
    conn.close()

init_db()

# ==============================================================================
# 🔑 설정 (.env 에서 로드)
# ==============================================================================
TOKEN = os.getenv("DISCORD_TOKEN", "").strip()

# 자동 AI 대화 채널 ID (선택)
AI_CHAT_CHANNEL_ID = int(os.getenv("AI_CHAT_CHANNEL_ID", "0") or "0")

# ==============================================================================
# 🤖 AI 모델 API 설정
# ==============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "google/gemma-4-26b-a4b-it:free"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "qwen/qwen3.6-27b"

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODEL = "minimaxai/minimax-m3"

_handled = set()
_in_progress = set()
_lock = asyncio.Lock()
audio_queue = asyncio.Queue()
audio_worker_task = None
voice_connection_locks = collections.defaultdict(asyncio.Lock)

guild_force_stop = {}
now_playing = {}
now_playing_source = {}  # 추가: 볼륨 조절을 위한 현재 오디오 소스 추적
guild_speed = {}         # 길드별 기본 배속 (기본값 1.0)
guild_speed_change = {}  # 길드별 재생 중 실시간 배속 변경 요청
now_playing_speed = {}   # 길드별 현재 재생 중인 곡의 배속

user_memory = collections.defaultdict(lambda: collections.deque(maxlen=10))  # 유저별 단기 기억 (최대 10개)
voice_join_times = {}  # 유저별 통화방 입장 시간 추적

intents = discord.Intents.default()
intents.message_content = True


class MyBot(commands.Bot):
    async def setup_hook(self):
        try:
            synced = await self.tree.sync()
            print(f"슬래시 명령어 {len(synced)}개 동기화 완료")
        except Exception as e:
            print(f"슬래시 명령어 동기화 실패: {e}")


bot = MyBot(command_prefix="!", intents=intents, help_command=None)

# ==============================================================================
# 🤖 AI 응답 (1순위: Gemini -> 2순위: OpenRouter -> 3순위: NVIDIA -> 4순위: Groq)
# ==============================================================================
async def _call_openai_format_ai(api_url, api_key, model, messages, temperature=0.7, max_tokens=1500):
    if not api_key:
        return None
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(api_url, headers=headers, json=payload, timeout=30) as resp:
            if resp.status == 200:
                data = await resp.json()
                msg = data["choices"][0].get("message", {})
                content = msg.get("content", "") or msg.get("reasoning_content", "")
                return content.strip() if content else None
            else:
                return None


async def _call_gemini_ai(prompt, system_prompt):
    if not GEMINI_API_KEY:
        return None
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1500}
    }
    headers = {"Content-Type": "application/json"}
    
    async with aiohttp.ClientSession() as session:
        async with session.post(GEMINI_URL, headers=headers, json=payload, timeout=30) as resp:
            if resp.status == 200:
                data = await resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    content = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
                    return content.strip() if content else None
            else:
                return None


async def get_ai_response(prompt: str, system_prompt: str = None, user_id: int = None) -> tuple[str, str]:
    if system_prompt is None:
        system_prompt = (
            "너는 디스코드 채널에서 사용자와 대화하는 정확하고 유쾌한 AI 비서야. "
            "한국의 인물, 아이돌, 최신 정보 등에 대해 확실하지 않거나 모르는 내용은 절대 지어내지 말고 솔직하게 모른다고 답해. "
            "한국어로 깔끔하고 명확하게 답변해줘."
        )

    # 메모리 연동
    if user_id is not None:
        memory = user_memory[user_id]
        if memory:
            memory_text = "\n".join([f"Q: {q}\nA: {a}" for q, a in memory])
            system_prompt += f"\n\n[최근 대화 기록 (참고용)]\n{memory_text}"

    # 1순위: Gemini API 시도
    try:
        result = await _call_gemini_ai(prompt, system_prompt)
        if result:
            if user_id is not None:
                user_memory[user_id].append((prompt, result))
            return result, "Gemini 3.5 Flash"
    except Exception:
        pass

    # OpenAI 포맷 공통 메시지 구성
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]

    # 2순위: OpenRouter (Gemma)
    try:
        result = await _call_openai_format_ai(OPENROUTER_URL, OPENROUTER_API_KEY, OPENROUTER_MODEL, messages)
        if result:
            if user_id is not None:
                user_memory[user_id].append((prompt, result))
            return result, "Gemma 4 (OpenRouter)"
    except Exception:
        pass

    # 3순위: NVIDIA API 폴백
    try:
        result = await _call_openai_format_ai(NVIDIA_URL, NVIDIA_API_KEY, NVIDIA_MODEL, messages)
        if result:
            if user_id is not None:
                user_memory[user_id].append((prompt, result))
            return result, "Minimax M3 (NVIDIA)"
    except Exception:
        pass

    # 4순위: Groq (Qwen)
    try:
        result = await _call_openai_format_ai(GROQ_URL, GROQ_API_KEY, GROQ_MODEL, messages)
        if result:
            if user_id is not None:
                user_memory[user_id].append((prompt, result))
            return result, "Qwen 3.6 (Groq)"
    except Exception:
        pass

    return "⚠️ 모든 AI 서버가 응답하지 않습니다. 잠시 후 다시 시도해 주세요.", "Error"


async def safe_send(channel, content):
    if channel:
        try:
            await channel.send(content)
        except discord.Forbidden:
            print(f"[권한 오류] 채널({channel.id})에 메시지를 보낼 수 없습니다.")
        except Exception as e:
            print(f"[메시지 전송 오류] {e}")


async def _cleanup_stale_voice_client(voice_client):
    """Discord.py에 남은 끊어진 음성 연결 객체를 안전하게 제거한다."""
    if voice_client is None:
        return

    try:
        await asyncio.wait_for(voice_client.disconnect(force=True), timeout=5)
    except Exception as e:
        print(f"[음성 연결 정리] 강제 연결 해제 실패, 캐시를 정리합니다: {e}")
        try:
            voice_client.stop()
        except Exception:
            pass
        try:
            voice_client.cleanup()
        except Exception as cleanup_error:
            print(f"[음성 연결 정리 오류] {cleanup_error}")


async def ensure_voice_connection(guild, target_channel):
    """서버별로 하나의 음성 연결만 만들고 끊어진 연결은 복구한다."""
    if guild is None or target_channel is None:
        raise ValueError("음성 채널 정보를 찾을 수 없습니다.")

    async with voice_connection_locks[guild.id]:
        voice_client = guild.voice_client

        # 이미 정상 연결되어 있으면 재접속하지 않고 기존 연결을 재사용한다.
        if voice_client is not None and voice_client.is_connected():
            if voice_client.channel and voice_client.channel.id != target_channel.id:
                await voice_client.move_to(target_channel)
            return voice_client

        # 자동 재연결 실패 후 내부 캐시에만 남은 객체를 먼저 제거한다.
        if voice_client is not None:
            await _cleanup_stale_voice_client(voice_client)

        last_error = None
        for attempt in range(2):
            try:
                return await target_channel.connect(timeout=20, reconnect=True)
            except (discord.ClientException, asyncio.TimeoutError) as e:
                last_error = e
                cached_client = guild.voice_client

                # 다른 요청이 먼저 연결을 끝냈다면 그 연결을 사용한다.
                if cached_client is not None and cached_client.is_connected():
                    if cached_client.channel and cached_client.channel.id != target_channel.id:
                        await cached_client.move_to(target_channel)
                    return cached_client

                if cached_client is not None:
                    await _cleanup_stale_voice_client(cached_client)

                if attempt == 0:
                    await asyncio.sleep(0.5)

        raise RuntimeError(f"음성 채널 연결에 실패했습니다: {last_error}")


# ==============================================================================
# 🎛️ AI 답변 조작 UI (버튼)
# ==============================================================================
class AIActionView(discord.ui.View):
    def __init__(self, original_prompt: str, last_answer: str, user_id: int):
        super().__init__(timeout=300)  # 5분 후 만료
        self.original_prompt = original_prompt
        self.last_answer = last_answer
        self.user_id = user_id

    async def _handle(self, interaction: discord.Interaction, system_instruction: str):
        if interaction.user.id != self.user_id:
            await interaction.response.send_message("❌ 이 버튼은 질문한 본인만 누를 수 있습니다.", ephemeral=True)
            return

        await interaction.response.defer()
        try:
            combined_prompt = (
                f"원래 질문: {self.original_prompt}\n"
                f"이전 답변: {self.last_answer[:500]}"
            )
            reply, model_name = await get_ai_response(combined_prompt, system_prompt=system_instruction, user_id=self.user_id)

            footer = f"\n\n-# ⚡ {model_name}"
            max_len = 1999 - len(footer)
            if len(reply) > max_len:
                reply = reply[:max_len - 10] + "\n...(생략됨)"

            new_view = AIActionView(self.original_prompt, reply, self.user_id)
            await interaction.followup.send(content=reply + footer, view=new_view)
        except Exception as e:
            print(f"[버튼 처리 오류] {e}")
            try:
                await interaction.followup.send("⚠️ 답변 생성 중 오류가 발생했습니다. 다시 시도해 주세요.")
            except Exception:
                pass

    @discord.ui.button(label="다시 답변", style=discord.ButtonStyle.primary)
    async def btn_retry(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._handle(interaction, "사용자의 질문에 대해 새로운 관점으로 다시 답변해줘. 한국어로 깔끔하게 답변해.")

    @discord.ui.button(label="더 자세히", style=discord.ButtonStyle.success)
    async def btn_detail(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._handle(interaction, "이전 답변을 바탕으로 훨씬 더 자세하고 깊이 있게 설명해줘. 구체적인 예시나 추가 정보를 포함해줘. 한국어로 답변해.")

    @discord.ui.button(label="짧게", style=discord.ButtonStyle.secondary)
    async def btn_short(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._handle(interaction, "이전 답변을 3줄 이하로 아주 짧고 간결하게 요약해줘. 한국어로 답변해.")

    @discord.ui.button(label="재미있게", style=discord.ButtonStyle.success)
    async def btn_fun(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._handle(interaction, "이전 답변 내용을 유머러스하고 재미있는 톤으로 바꿨서 다시 답변해줘. 한국어로 답변해.")


# ==============================================================================
# 🎛️ 재생 위치 추적 오디오 소스 (실시간 배속 변경 지원)
# ==============================================================================
class TrackedAudioSource(discord.PCMVolumeTransformer):
    """
    재생 중인 오디오의 원본 파일 내 재생 시점(초)을 실시간으로 추적하는 오디오 소스.
    1프레임(20ms)을 읽을 때마다 배속을 감안하여 원본 파일 기준 진행 시간을 누적합니다.
    이를 통해 곡 재생 도중 배속을 변경할 때 현재 위치에서 즉시 이어 재생할 수 있습니다.
    """
    def __init__(self, original, volume=1.0, speed=1.0, start_position=0.0):
        super().__init__(original, volume=volume)
        self.speed = speed
        self.position = float(start_position)

    def read(self):
        data = super().read()
        if data:
            # 48kHz, 16-bit, stereo: 1프레임 = 20ms = 0.02초
            # speed 배속으로 재생 시 원본 파일 기준 진행 시간은 0.02 * speed 초
            self.position += 0.02 * self.speed
        return data


# ==============================================================================
# 🎵 오디오 워커 (7개 안전장치 포함 + 실시간 배속 조절)
# ==============================================================================
async def audio_worker():
    await bot.wait_until_ready()
    while not bot.is_closed():
        item = await audio_queue.get()
        vc = item.get("vc")
        item_guild_id = item.get("guild_id")
        item_guild = bot.get_guild(item_guild_id) if item_guild_id else None
        if item_guild and item_guild.voice_client and item_guild.voice_client.is_connected():
            # 대기 중 연결이 복구/교체됐다면 오래된 객체 대신 최신 연결을 사용한다.
            vc = item_guild.voice_client
        filename = ""
        channel = item.get("channel")
        try:
            # [안전장치 1] 음성 채널 연결 상태 사전 확인
            if not vc or not vc.is_connected():
                await safe_send(channel, "⚠️ 봇이 음성 채널에 연결되어 있지 않습니다.")
                continue

            if item["type"] == "tts":
                text = item["content"]
                tts = gTTS(text=text, lang="ko")
                filename = f"tts_{random.randint(1000, 9999)}.mp3"
                tts.save(filename)
                # [안전장치 2] FFmpeg -vn 옵션으로 비디오 스트림 무시 (오류 원천 차단)
                audio_source = discord.PCMVolumeTransformer(discord.FFmpegPCMAudio(filename, options="-vn"), volume=0.5)
                vc.play(audio_source)
                while vc.is_playing():
                    await asyncio.sleep(0.5)

            elif item["type"] == "youtube":
                url = item["url"]
                target_vol = item.get("volume", 0.15)
                repeat_count = item.get("repeat", 1)
                target_speed = item.get("speed", guild_speed.get(vc.guild.id, 1.0))
                target_speed = max(0.5, min(round(float(target_speed), 2), 2.0))

                await safe_send(channel, "🎵 곡 다운로드 중... (잠시만 기다려주세요)")

                random_id = random.randint(10000, 99999)
                dl_opts = {
                    "format": "bestaudio/best",
                    "outtmpl": f"yt_{random_id}.%(ext)s",
                    "noplaylist": True,
                    "quiet": True,
                    "no_warnings": True,
                    "ignoreerrors": False,
                    "socket_timeout": 20,
                    "retries": 5,
                    "fragment_retries": 5,
                    "extractor_args": {"youtube": ["player_client=web_creator,mweb,ios"]},
                    "http_headers": {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                        "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
                    },
                }

                # [안전장치 4] 유튜브 다운로드 실패 시 에러 알림 후 다음 대기열 진행
                try:
                    with yt_dlp.YoutubeDL(dl_opts) as ydl:
                        info = await bot.loop.run_in_executor(None, lambda: ydl.extract_info(url, download=True))
                        if info is None:
                            await safe_send(channel, "❌ 검색 결과를 찾을 수 없습니다. (비공개 처리되었거나 삭제된 영상일 수 있습니다.)")
                            continue
                        if "entries" in info:
                            entries = info["entries"]
                            if not entries:
                                await safe_send(channel, "❌ 검색 결과를 찾을 수 없습니다.")
                                continue
                            info = entries[0]
                        title = info.get("title", "알 수 없는 곡")
                        filename = ydl.prepare_filename(info)
                except Exception as yt_err:
                    await safe_send(channel, "❌ 노래를 다운로드하는 중 오류가 발생했습니다. (유튜브에서 차단되었거나 삭제된 영상입니다.)")
                    print(f"[yt-dlp 오류] {yt_err}")
                    continue

                # [안전장치 5] 파일 실제 존재 여부 확인
                if not os.path.exists(filename):
                    await safe_send(channel, "❌ 다운로드된 파일을 찾을 수 없습니다. 다시 시도해 주세요.")
                    continue

                repeat_text = "무한 반복" if repeat_count == 0 else f"{repeat_count}회"
                speed_text = f", {target_speed}배속" if target_speed != 1.0 else ""
                await safe_send(channel, f"▶️ 재생 시작: **{title}** (볼륨: {int(target_vol * 100)}%, {repeat_text}{speed_text})")

                guild_id = vc.guild.id
                guild_force_stop[guild_id] = False
                guild_speed_change.pop(guild_id, None)
                now_playing[guild_id] = title
                now_playing_speed[guild_id] = target_speed
                played_count = 0

                current_pos = 0.0
                current_speed = target_speed

                while True:
                    # [안전장치 6] 매 루프마다 연결 상태 재확인
                    if not vc.is_connected():
                        break

                    # FFmpeg 실행 옵션 및 배속 필터 구성
                    before_opts = f"-ss {current_pos:.2f}" if current_pos > 0 else None
                    filter_opt = f'-filter:a "atempo={current_speed}"' if current_speed != 1.0 else ""
                    opts = f"-vn {filter_opt}".strip()

                    # [안전장치 7] FFmpeg 재생 시작 실패 시 안전하게 탈출
                    try:
                        raw_source = discord.FFmpegPCMAudio(
                            filename,
                            before_options=before_opts,
                            options=opts
                        )
                        audio_source = TrackedAudioSource(
                            raw_source,
                            volume=target_vol,
                            speed=current_speed,
                            start_position=current_pos
                        )
                        now_playing_source[guild_id] = audio_source
                        vc.play(audio_source)
                    except Exception as play_err:
                        print(f"[FFmpeg 재생 오류] {play_err}")
                        await safe_send(channel, "⚠️ 이 곡을 재생하는 중 문제가 발생했습니다. 건너뜁니다.")
                        break

                    while vc.is_playing() or vc.is_paused():
                        await asyncio.sleep(0.5)

                    if guild_force_stop.get(guild_id, False) or not vc.is_connected():
                        break

                    # 재생 중 배속 변경 요청이 발생한 경우
                    if guild_speed_change.get(guild_id) is not None:
                        new_speed = guild_speed_change.pop(guild_id)
                        current_pos = max(0.0, audio_source.position)
                        current_speed = new_speed
                        target_vol = audio_source.volume  # 현재 볼륨 유지
                        now_playing_speed[guild_id] = new_speed
                        continue

                    # 정상 완곡 재생 완료 시 반복 카운트 증가
                    current_pos = 0.0
                    played_count += 1
                    if repeat_count > 0 and played_count >= repeat_count:
                        break

                now_playing.pop(guild_id, None)
                now_playing_source.pop(guild_id, None)
                now_playing_speed.pop(guild_id, None)
                guild_speed_change.pop(guild_id, None)

        except Exception as e:
            print(f"[오디오 큐 에러] {e}")
        finally:
            if filename and os.path.exists(filename):
                try:
                    os.remove(filename)
                except:
                    pass
            audio_queue.task_done()


# ==============================================================================
# 🔧 이벤트
# ==============================================================================
@bot.event
async def on_voice_state_update(member, before, after):
    if member.bot: return
    
    user_id = member.id
    now = datetime.now()
    
    # 들어올 때 (before.channel None -> after.channel)
    if before.channel is None and after.channel is not None:
        voice_join_times[user_id] = now
        
    # 나갈 때 (before.channel -> after.channel None)
    elif before.channel is not None and after.channel is None:
        join_time = voice_join_times.pop(user_id, None)
        if join_time:
            diff = (now - join_time).total_seconds()
            conn = sqlite3.connect(DB_FILE)
            c = conn.cursor()
            c.execute("SELECT total_seconds FROM voice_logs WHERE user_id = ?", (user_id,))
            row = c.fetchone()
            if row:
                c.execute("UPDATE voice_logs SET total_seconds = total_seconds + ? WHERE user_id = ?", (int(diff), user_id))
            else:
                c.execute("INSERT INTO voice_logs (user_id, total_seconds) VALUES (?, ?)", (user_id, int(diff)))
            conn.commit()
            conn.close()

@bot.event
async def on_ready():
    global audio_worker_task
    print(f"봇 로그인 성공: {bot.user} (ID: {bot.user.id})")
    if audio_worker_task is None or audio_worker_task.done():
        audio_worker_task = asyncio.create_task(audio_worker())


@bot.event
async def on_message(message):
    if message.author.bot:
        return
    async with _lock:
        if message.id in _handled or message.id in _in_progress:
            return
        _in_progress.add(message.id)
    try:
        await bot.process_commands(message)

        if not message.content.startswith(("!", "/")):
            # 1. 자동 AI 응답 채널 처리 (지정한 채널 ID)
            if message.channel.id == AI_CHAT_CHANNEL_ID:
                async with message.channel.typing():
                    reply, model_name = await get_ai_response(message.content, user_id=message.author.id)
                    
                    footer = f"\n\n-# ⚡ {model_name}"
                    max_len = 1999 - len(footer)
                    
                    if len(reply) > max_len:
                        reply = reply[:max_len-10] + "\n...(생략됨)"
                    
                    view = AIActionView(message.content, reply, message.author.id)
                    await message.reply(reply + footer, mention_author=False, view=view)

            # 2. 음성 채널 채팅방 TTS 처리
            elif str(message.channel.type) == "voice":
                try:
                    vc = await ensure_voice_connection(message.guild, message.channel)
                except Exception as e:
                    print(f"음성 채널 자동 접속 실패: {e}")
                    vc = None
                if vc and vc.is_connected():
                    await audio_queue.put({
                        "type": "tts", "vc": vc, "guild_id": message.guild.id,
                        "content": message.content, "channel": message.channel
                    })
    finally:
        async with _lock:
            _in_progress.discard(message.id)
            _handled.add(message.id)
            if len(_handled) > 500:
                oldest = next(iter(_handled))
                _handled.discard(oldest)


# ==============================================================================
# 🎵 노래 관련 명령어
# ==============================================================================
@bot.command(name="노래재생")
async def play_music(ctx, *, args: str = None):
    if not args:
        await ctx.send(
            "❌ 사용법: `!노래재생 <유튜브링크> [볼륨] [회수] [배속]`\n"
            "예시: `!노래재생 https://www.youtube.com/watch?v=...`\n"
            "예시(옵션 포함): `!노래재생 https://www.youtube.com/watch?v=... 20 1 1.4`"
        )
        return

    tokens = args.split()
    url = tokens[0]
    if not (url.startswith(("http://", "https://")) and any(d in url for d in ["youtube.com", "youtu.be", "music.youtube.com"])):
        await ctx.send("❌ 올바른 유튜브 또는 유튜브 뮤직 링크만 입력해 주세요!\n예시: `!노래재생 https://www.youtube.com/watch?v=...`")
        return

    vol = 15
    repeat = 1
    speed = guild_speed.get(ctx.guild.id, 1.0)

    extra = tokens[1:]
    if len(extra) >= 1:
        try:
            vol = int(extra[0])
        except ValueError:
            pass
    if len(extra) >= 2:
        try:
            repeat = int(extra[1])
        except ValueError:
            pass
    if len(extra) >= 3:
        try:
            clean_s = extra[2].replace("배속", "").replace("x", "")
            speed = float(clean_s)
        except ValueError:
            pass

    if vol < 1: vol = 1
    if vol > 100: vol = 100
    if repeat < 0: repeat = 0
    if speed < 0.5: speed = 0.5
    if speed > 2.0: speed = 2.0
    speed = round(speed, 2)

    if ctx.guild is None or not getattr(ctx.author, "voice", None):
        await ctx.send("❌ 먼저 통화방(음성 채널)에 접속해 주세요!")
        return
    try:
        vc = await ensure_voice_connection(ctx.guild, ctx.author.voice.channel)
    except Exception as e:
        print(f"[노래재생 음성 연결 오류] {e}")
        await ctx.send("❌ 음성 채널 연결을 복구하지 못했습니다. 잠시 후 다시 시도해 주세요.")
        return

    repeat_text = "무한" if repeat == 0 else f"{repeat}회"
    speed_text = f", 배속: {speed}배속" if speed != 1.0 else ""
    await ctx.send(f"✅ 대기열에 추가되었습니다! (볼륨: {vol}%, 반복: {repeat_text}{speed_text})")
    await audio_queue.put({
        "type": "youtube", "vc": vc, "guild_id": ctx.guild.id, "url": url,
        "channel": ctx.channel, "volume": vol / 100.0, "repeat": repeat, "speed": speed
    })


@bot.tree.command(name="노래재생", description="유튜브 링크로 노래를 설정과 함께 재생합니다.")
@app_commands.describe(
    url="유튜브 또는 유튜브 뮤직 링크",
    볼륨="소리 크기 (1~100, 기본값 15)",
    회수="반복 재생 횟수 (기본값 1회, 0을 입력하면 무한 반복)",
    배속="재생 속도 (0.5 ~ 2.0배속, 기본값 1.0)"
)
async def play_music_slash(interaction: discord.Interaction, url: str, 볼륨: int = 15, 회수: int = 1, 배속: float = 1.0):
    if not (url.startswith(("http://", "https://")) and any(d in url for d in ["youtube.com", "youtu.be", "music.youtube.com"])):
        await interaction.response.send_message("❌ 올바른 유튜브 또는 유튜브 뮤직 링크만 입력해 주세요!", ephemeral=True)
        return
    if interaction.guild is None or not getattr(interaction.user, "voice", None):
        await interaction.response.send_message("❌ 먼저 통화방(음성 채널)에 접속해 주세요!", ephemeral=True)
        return

    # 음성 연결은 3초 이상 걸릴 수 있으므로 먼저 Discord에 응답을 보낸다.
    await interaction.response.defer(thinking=True)
    try:
        vc = await ensure_voice_connection(interaction.guild, interaction.user.voice.channel)
    except Exception as e:
        print(f"[노래재생 음성 연결 오류] {e}")
        await interaction.followup.send(
            "❌ 음성 채널 연결을 복구하지 못했습니다. 잠시 후 다시 시도해 주세요.",
            ephemeral=True
        )
        return
    if 볼륨 < 1: 볼륨 = 1
    if 볼륨 > 100: 볼륨 = 100
    if 회수 < 0: 회수 = 0
    if 배속 < 0.5: 배속 = 0.5
    if 배속 > 2.0: 배속 = 2.0
    배속 = round(배속, 2)

    repeat_text = "무한" if 회수 == 0 else f"{회수}회"
    speed_text = f", 배속: {배속}배속" if 배속 != 1.0 else ""
    await interaction.followup.send(f"✅ 대기열에 추가! (링크: {url} / 볼륨: {볼륨}%, 반복: {repeat_text}{speed_text})")
    await audio_queue.put({
        "type": "youtube", "vc": vc, "guild_id": interaction.guild.id, "url": url,
        "channel": interaction.channel, "volume": 볼륨 / 100.0, "repeat": 회수, "speed": 배속
    })


@bot.command(name="배속", aliases=["속도"])
async def speed_cmd(ctx, speed_str: str = None):
    guild_id = ctx.guild.id
    if speed_str is None:
        current_speed = now_playing_speed.get(guild_id, guild_speed.get(guild_id, 1.0))
        await ctx.send(
            f"ℹ️ 현재 재생 배속: **{current_speed}배속**\n"
            f"설정 방법: `!배속 [0.5~2.0]` (예: `!배속 1.4`)"
        )
        return

    try:
        clean_speed = speed_str.replace("배속", "").replace("x", "")
        speed = float(clean_speed)
    except ValueError:
        await ctx.send("❓ 올바른 숫자를 입력해 주세요! (예: `!배속 1.4`)")
        return

    if not (0.5 <= speed <= 2.0):
        await ctx.send("⚠️ 배속은 **0.5 ~ 2.0** 사이로 설정해 주세요. (예: `!배속 1.4`)")
        return

    speed = round(speed, 2)
    guild_speed[guild_id] = speed

    vc = ctx.guild.voice_client
    if vc and (vc.is_playing() or vc.is_paused()) and guild_id in now_playing:
        guild_speed_change[guild_id] = speed
        now_playing_speed[guild_id] = speed
        vc.stop()
        await ctx.send(f"⚡ 현재 재생 중인 노래의 배속을 **{speed}배속**으로 변경했습니다!")
    else:
        await ctx.send(f"⚡ 기본 배속을 **{speed}배속**으로 설정했습니다. (다음 곡부터 적용)")


@bot.tree.command(name="배속", description="노래 재생 속도(배속)를 조절합니다.")
@app_commands.describe(배속="설정할 재생 속도 (0.5 ~ 2.0, 예: 1.4)")
async def speed_slash(interaction: discord.Interaction, 배속: float):
    guild_id = interaction.guild_id
    if not (0.5 <= 배속 <= 2.0):
        await interaction.response.send_message("⚠️ 배속은 **0.5 ~ 2.0** 사이로 설정해 주세요. (예: 1.4)", ephemeral=True)
        return

    speed = round(배속, 2)
    guild_speed[guild_id] = speed

    vc = interaction.guild.voice_client
    if vc and (vc.is_playing() or vc.is_paused()) and guild_id in now_playing:
        guild_speed_change[guild_id] = speed
        now_playing_speed[guild_id] = speed
        vc.stop()
        await interaction.response.send_message(f"⚡ 현재 재생 중인 노래의 배속을 **{speed}배속**으로 변경했습니다!")
    else:
        await interaction.response.send_message(f"⚡ 기본 배속을 **{speed}배속**으로 설정했습니다. (다음 곡부터 적용)")


@bot.command(name="정지")
async def stop_music(ctx):
    guild_id = ctx.guild.id
    guild_force_stop[guild_id] = True
    guild_speed_change.pop(guild_id, None)
    vc = ctx.guild.voice_client
    if vc and (vc.is_playing() or vc.is_paused()):
        vc.stop()
        await ctx.send("🛑 재생을 정지했습니다.")
    else:
        await ctx.send("⚠️ 현재 재생 중인 곡이 없습니다.")


@bot.command(name="일시정지")
async def pause_music(ctx):
    vc = ctx.guild.voice_client
    if vc and vc.is_playing():
        vc.pause()
        await ctx.send("⏸️ 일시정지했습니다. `!다시재생`으로 이어서 들을 수 있어요!")
    else:
        await ctx.send("⚠️ 현재 재생 중인 곡이 없습니다.")


@bot.command(name="다시재생")
async def resume_music(ctx):
    vc = ctx.guild.voice_client
    if vc and vc.is_paused():
        vc.resume()
        await ctx.send("▶️ 다시 재생합니다!")
    else:
        await ctx.send("⚠️ 일시정지된 곡이 없습니다.")


@bot.command(name="대기열")
async def show_queue_cmd(ctx):
    guild_id = ctx.guild.id
    current = now_playing.get(guild_id)
    cur_speed = now_playing_speed.get(guild_id, 1.0)
    q_list = list(audio_queue._queue)

    if not current and not q_list:
        await ctx.send("📭 현재 대기열이 비어 있습니다.")
        return

    msg = "📜 **현재 재생 대기열**\n"
    if current:
        speed_str = f" ({cur_speed}배속)" if cur_speed != 1.0 else ""
        msg += f"🔊 **지금 재생 중:** {current}{speed_str}\n\n"
    if q_list:
        for i, item in enumerate(q_list):
            if item["type"] == "youtube":
                url_text = item["url"].replace("ytsearch1:", "")
                item_speed = item.get("speed", 1.0)
                speed_str = f" ({item_speed}배속)" if item_speed != 1.0 else ""
                msg += f"**{i + 1}.** 🎵 {url_text}{speed_str}\n"
            elif item["type"] == "tts":
                msg += f"**{i + 1}.** 🗣️ TTS 메시지\n"
    else:
        msg += "_(대기 중인 곡 없음)_"
    await ctx.send(msg)


@bot.tree.command(name="대기열", description="현재 재생 대기 중인 곡들의 목록을 보여줍니다.")
async def show_queue_slash(interaction: discord.Interaction):
    guild_id = interaction.guild_id
    current = now_playing.get(guild_id)
    cur_speed = now_playing_speed.get(guild_id, 1.0)
    q_list = list(audio_queue._queue)

    if not current and not q_list:
        await interaction.response.send_message("📭 현재 대기열이 비어 있습니다.")
        return

    msg = "📜 **현재 재생 대기열**\n"
    if current:
        speed_str = f" ({cur_speed}배속)" if cur_speed != 1.0 else ""
        msg += f"🔊 **지금 재생 중:** {current}{speed_str}\n\n"
    if q_list:
        for i, item in enumerate(q_list):
            if item["type"] == "youtube":
                url_text = item["url"].replace("ytsearch1:", "")
                item_speed = item.get("speed", 1.0)
                speed_str = f" ({item_speed}배속)" if item_speed != 1.0 else ""
                msg += f"**{i + 1}.** 🎵 {url_text}{speed_str}\n"
            elif item["type"] == "tts":
                msg += f"**{i + 1}.** 🗣️ TTS 메시지\n"
    else:
        msg += "_(대기 중인 곡 없음)_"
    await interaction.response.send_message(msg)


@bot.command(name="볼륨")
async def volume(ctx, vol: int = None):
    if vol is None or not (1 <= vol <= 100):
        await ctx.send("❓ 사용법: `!볼륨 [1~100]`")
        return
    
    guild_id = ctx.guild.id
    source = now_playing_source.get(guild_id)
    if source:
        source.volume = vol / 100.0
        await ctx.send(f"🔊 볼륨을 **{vol}%**로 조절했습니다.")
    else:
        await ctx.send("⚠️ 현재 재생 중인 곡이 없거나 볼륨을 조절할 수 없는 상태입니다.")


@bot.tree.command(name="볼륨", description="현재 재생 중인 음악의 볼륨을 조절합니다 (1~100).")
@app_commands.describe(볼륨="소리 크기 (1~100)")
async def volume_slash(interaction: discord.Interaction, 볼륨: int):
    if not (1 <= 볼륨 <= 100):
        await interaction.response.send_message("❌ 볼륨은 1에서 100 사이의 숫자로 설정해 주세요.", ephemeral=True)
        return
    guild_id = interaction.guild_id
    source = now_playing_source.get(guild_id)
    if source:
        source.volume = 볼륨 / 100.0
        await interaction.response.send_message(f"🔊 볼륨을 **{볼륨}%**로 조절했습니다.")
    else:
        await interaction.response.send_message("⚠️ 현재 재생 중인 곡이 없거나 볼륨을 조절할 수 없는 상태입니다.", ephemeral=True)

@bot.command(name="통화방로그")
async def voice_log(ctx):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT user_id, total_seconds FROM voice_logs ORDER BY total_seconds DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    
    if not rows:
        await ctx.send("📭 아직 기록된 통화방 접속 기록이 없습니다.")
        return
        
    embed = discord.Embed(title="🎙️ 통화방 누적 접속 시간 랭킹", color=0x2ecc71)
    for idx, (uid, total_sec) in enumerate(rows):
        hours = total_sec // 3600
        mins = (total_sec % 3600) // 60
        secs = total_sec % 60
        time_str = f"{hours}시간 {mins}분 {secs}초" if hours > 0 else f"{mins}분 {secs}초"
        
        member = ctx.guild.get_member(uid)
        name = member.display_name if member else f"알 수 없음(ID: {uid})"
        embed.add_field(name=f"{idx+1}위. {name}", value=time_str, inline=False)
        
    await ctx.send(embed=embed)


# ==============================================================================
# 🏓 핑 (ping / 핑 둘 다 지원)
# ==============================================================================
@bot.command(name="ping", aliases=["핑"])
async def ping(ctx):
    latency_ms = round(bot.latency * 1000)
    start = time.perf_counter()
    msg = await ctx.send("측정 중...")
    end = time.perf_counter()
    api_ms = round((end - start) * 1000)
    await msg.edit(content=f"🏓 **Pong!**\n• 봇 지연시간: **{latency_ms}ms**\n• API 응답속도: **{api_ms}ms**")


# ==============================================================================
# 🌐 번역
# ==============================================================================
@bot.command(name="번역")
async def translate(ctx, *, 문장: str = None):
    if not 문장:
        await ctx.send("❓ 번역할 문장을 입력해 주세요! 예시: `!번역 Hello, how are you?`")
        return
    async with ctx.typing():
        system = (
            "너는 전문 번역가야. 사용자가 입력한 문장의 언어를 자동으로 감지해서 한국어로 번역해. "
            "만약 입력이 이미 한국어라면 영어로 번역해. "
            "번역 결과만 깔끔하게 출력하고, 부가 설명은 절대 하지 마."
        )
        result, model_name = await get_ai_response(문장, system_prompt=system)
    await ctx.send(f"🌐 **번역 결과**\n📝 **원문:** {문장}\n🔄 **번역:** {result}\n-# ⚡ {model_name}")


# ==============================================================================
# 💬 DM (일반 채팅 !dm 과 슬래시 /dm 둘 다 완벽 지원)
# ==============================================================================
MAX_DM_COUNT = 10


@bot.command(name="dm")
async def dm_command(ctx, 유저: discord.Member = None, 횟수: int = 1, *, 메시지: str = None):
    if 유저 is None or 메시지 is None:
        await ctx.send("❓ 사용법: `!dm @유저 횟수 메시지`\n예시: `!dm @준석 3 안녕하세요!`")
        return
    if 횟수 < 1 or 횟수 > MAX_DM_COUNT:
        await ctx.send(f"❌ 횟수는 1~{MAX_DM_COUNT}번 사이여야 합니다.")
        return
    await ctx.send(f"✅ {유저.mention}님에게 DM을 {횟수}번 보냅니다!")
    for i in range(횟수):
        try:
            msg_content = f"{메시지} ({i + 1}/{횟수})" if 횟수 > 1 else 메시지
            await 유저.send(msg_content)
            if i < 횟수 - 1:
                await asyncio.sleep(1)
        except discord.Forbidden:
            await ctx.send(f"❌ {유저.mention}님에게 DM을 보낼 수 없습니다. (DM이 막혀있을 수 있습니다.)")
            break
        except Exception as e:
            await ctx.send(f"❌ DM 전송 중 오류 발생: {e}")
            break


@bot.tree.command(name="dm", description="특정 유저에게 DM(개인 메시지)을 여러 번 보냅니다.")
@app_commands.describe(
    유저="DM을 보낼 유저를 선택하세요",
    메시지="보낼 메시지 내용",
    횟수="보낼 횟수 (기본 1회)"
)
async def dm_command_slash(interaction: discord.Interaction, 유저: discord.Member, 메시지: str, 횟수: int = 1):
    if 횟수 < 1 or 횟수 > MAX_DM_COUNT:
        await interaction.response.send_message(f"❌ 횟수는 1~{MAX_DM_COUNT}번 사이여야 합니다.", ephemeral=True)
        return
    await interaction.response.send_message(f"✅ {유저.mention}님에게 DM을 {횟수}번 보냅니다!")
    for i in range(횟수):
        try:
            msg_content = f"{메시지} ({i + 1}/{횟수})" if 횟수 > 1 else 메시지
            await 유저.send(msg_content)
            if i < 횟수 - 1:
                await asyncio.sleep(1)
        except discord.Forbidden:
            await interaction.followup.send(f"❌ {유저.mention}님에게 DM을 보낼 수 없습니다. (DM이 막혀있을 수 있습니다.)")
            break
        except Exception as e:
            await interaction.followup.send(f"❌ DM 전송 중 오류 발생: {e}")
            break


# ==============================================================================
# 📌 기본 명령어
# ==============================================================================
@bot.command(name="준석")
async def junseok(ctx):
    await ctx.send("준석이다 ㅋ")


@bot.command(name="신고문장")
async def valorant_report(ctx):
    await ctx.send(
        "카르텔 권유, 욕, 패드립, 성매매광고, 성희롱,\n\n"
        "여성 비하발언, 성추행, 마약판매글, 흑인비하 발언,\n\n"
        "강간, 중국인 비하, 동양인 비하, 인신매매 광고, 강도,\n\n"
        "살인, 특수폭행, 마약광고, 도박 광고, "
        "장기밀매 판매글, 장애인 비하발언, 살인미수"
    )


@bot.command(name="민우")
async def minwoo(ctx):
    await ctx.send(
        "이민우는 2015년 KIA 타이거즈의 1차 지명을 받고 프로에 데뷔한 우완 투수이다.\n\n"
        "이민우는 2022년 트레이드를 통해 한화 이글스로 이적한 선수이며, 현재 팀의 핵심 불펜으로 활약하고 있다.\n\n"
        "이민우는 묵직한 패스트볼과 다양한 변화구를 바탕으로 마운드를 든든하게 지키는 투수이다."
    )

    
    
@bot.command(name="박박지지우우")
async def jisung(ctx):
    await ctx.send("대한민국의 댄스스포츠 선수.서울예술고등학교에서 발레를 전공했고, 영국의 라반센터에서 현대무용을 전공했다. 댄스스포츠 동양인 최초 세계 랭킹 7위에 오른 실력자이며, 한국 댄스스포츠 사상 처음으로 국제 종합대회에서 수상한 댄스스포츠계의 스타다. MBC 무한도전 셀 위 댄스 특집에 출연했던 박지은 선수의 동생이기도 한 박지우는 2004년 동양선수로는 최초로 블랙풀 대회 12강에 올랐고 2005년 누나 박지은과 함께 마카오 동아시안 게임 차차차 부문 금메달을 땄다.")

    
    
@bot.command(name="진우")
async def jisung(ctx):
    await ctx.send("케이팝 데몬 헌터스의 남주인공. Saja Boys의 리더로 그룹에서 센터, 메인 보컬을 맡고 있으며 귀마의 최측근이다.")

    
@bot.command(name="제트")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/jett-13")

    
    
@bot.command(name="바이퍼")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/awsi-awiper")


@bot.command(name="게코")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/gekko-valorant-4")

@bot.command(name="체임버")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/czdam-chamber-1")


@bot.command(name="브림스톤")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/brimstone-valorant-brimstone")


@bot.command(name="소바")
async def jisung(ctx):
    await ctx.send("https://klipy.com/gifs/sova-valorant-4")

@bot.command(name="명진")
async def myungjin(ctx):
    await ctx.send("명진이는 고트고 🐐 고추다 🌶️ ")


@bot.command(name="지성")
async def jisung(ctx):
    await ctx.send("지성이다 ㅋ")

    
@bot.command(name="정후형")
async def jisung(ctx):
    await ctx.send("샌프란시스코 자이언츠 소속 외야수.프로 입성 이후 외야수로 포지션을 전향하였고 데뷔시즌인 2017년에 10년 만의 순수 고졸 KBO 신인상을 받았다. 고졸 신인 데뷔 시즌 최다 안타 및 2022년 KBO MVP 수상, 5년 연속 KBO 골든글러브와 2년 연속 타격왕을 비롯한 다수의 수상 실적을 보유하고 있다.")


@bot.command(name="뽑기")
async def pick(ctx):
    members = ["준석", "민우", "명진", "지성"]
    chosen = random.choice(members)
    await ctx.send(f"🎲 당첨된 사람: **{chosen}**! ㅋ")


# ==============================================================================
# 🤖 AI 답변
# ==============================================================================
@bot.command(name="ai답변")
async def ai_answer(ctx, *, 질문: str = None):
    if not 질문:
        await ctx.send("❓ 질문을 입력해 주세요! 예시: `!ai답변 오늘 날씨 어때?`")
        return
    async with ctx.typing():
        reply, model_name = await get_ai_response(질문, user_id=ctx.author.id)
    header = f"🤖 **[AI 답변]**\n❓ **질문:** {질문}\n\n💬 **답변:**\n"
    
    footer = f"\n\n-# ⚡ {model_name}"
    max_len = 1999 - len(header) - len(footer)
    
    if len(reply) > max_len:
        reply = reply[:max_len-10] + "\n...(생략됨)"
    
    full_msg = header + reply + footer
    view = AIActionView(질문, reply, ctx.author.id)
    await ctx.send(full_msg, view=view)


# ==============================================================================
# 🎨 이미지 생성
# ==============================================================================
@bot.command(name="이미지생성")
async def generate_image(ctx, *, 프롬프트: str = None):
    if not 프롬프트:
        await ctx.send("❓ 프롬프트를 입력해 주세요! 예시: `!이미지생성 a cat in space`")
        return
    async with ctx.typing():
        encoded = quote(프롬프트)
        img_url = f"https://image.pollinations.ai/prompt/{encoded}?model=flux&width=1024&height=1024&nologo=true"
        embed = discord.Embed(
            title="🎨 AI 이미지 생성 완료!",
            description=f"**프롬프트:** {프롬프트}",
            color=0x9b59b6
        )
        embed.set_image(url=img_url)
        embed.set_footer(text="Powered by Pollinations AI (flux model)")
        await ctx.send(embed=embed)


# ==============================================================================
# ⛅ 날씨
# ==============================================================================
@bot.command(name="날씨")
async def weather(ctx, *, 지역: str = None):
    if not 지역:
        await ctx.send("❓ 지역명을 입력해 주세요! 예시: `!날씨 서울`, `!날씨 부산`")
        return
    async with ctx.typing():
        try:
            CITY_MAP = {
                "서울": "Seoul", "부산": "Busan", "대구": "Daegu", "인천": "Incheon",
                "광주": "Gwangju", "대전": "Daejeon", "울산": "Ulsan", "세종": "Sejong",
                "수원": "Suwon", "제주": "Jeju", "제주도": "Jeju", "전주": "Jeonju",
                "청주": "Cheongju", "천안": "Cheonan", "성남": "Seongnam", "고양": "Goyang",
                "용인": "Yongin", "창원": "Changwon", "포항": "Pohang", "안동": "Andong",
                "강릉": "Gangneung", "원주": "Wonju", "구미": "Gumi", "구리": "Guri",
                "여수": "Yeosu", "순천": "Suncheon", "목포": "Mokpo",
            }
            search_city = CITY_MAP.get(지역, 지역)
            encoded_city = quote(search_city)
            url = f"https://wttr.in/{encoded_city}?format=j1&lang=ko"
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=10) as resp:
                    if resp.status != 200:
                        await ctx.send("❌ 날씨 정보를 가져오지 못했습니다.\n지역명 예시: `!날씨 서울`, `!날씨 부산`, `!날씨 제주`")
                        return
                    data = await resp.json(content_type=None)
            current = data["current_condition"][0]
            area = data["nearest_area"][0]
            area_name = area["areaName"][0]["value"]
            temp_c = current["temp_C"]
            feels_like = current["FeelsLikeC"]
            humidity = current["humidity"]
            wind_kmph = current["windspeedKmph"]
            desc = current["lang_ko"][0]["value"] if current.get("lang_ko") else current["weatherDesc"][0]["value"]
            uv = current["uvIndex"]
            weather_code = int(current["weatherCode"])
            if weather_code == 113: emoji = "☀️"
            elif weather_code in [116, 119, 122]: emoji = "⛅"
            elif weather_code in [176, 293, 296, 299, 302, 305, 308, 311, 314, 317, 320, 323, 326]: emoji = "🌧️"
            elif weather_code in [200, 386, 389, 392, 395]: emoji = "⛈️"
            elif weather_code in [179, 182, 185, 329, 332, 335, 338, 350, 368, 371, 374, 377]: emoji = "🌨️"
            else: emoji = "🌫️"
            embed = discord.Embed(title=f"{emoji} {area_name} 현재 날씨", description=f"**{desc}**", color=0x3498db)
            embed.add_field(name="🌡️ 기온", value=f"{temp_c}°C (체감 {feels_like}°C)", inline=True)
            embed.add_field(name="💧 습도", value=f"{humidity}%", inline=True)
            embed.add_field(name="💨 풍속", value=f"{wind_kmph} km/h", inline=True)
            embed.add_field(name="🔆 자외선 지수", value=uv, inline=True)
            embed.set_footer(text="날씨 정보 제공: wttr.in")
            await ctx.send(embed=embed)
        except Exception as e:
            await ctx.send(f"❌ 날씨 조회 오류가 발생했습니다.\n지역명 예시: `!날씨 서울`, `!날씨 부산`, `!날씨 제주`")


# ==============================================================================
# 📜 도움말
# ==============================================================================
@bot.command(name="도움말")
async def help_cmd(ctx):
    msg = (
        "📜 **디스코드 봇 명령어 안내**\n\n"
        "**📌 기본**\n"
        "• `!준석` `!민우` `!명진` `!지성` ➡️ 멤버 소환 ㅋ\n"
        "• `!뽑기` ➡️ 무작위 멤버 지목 🎲\n"
        "• `!핑` (`!ping`) ➡️ 봇 반응 속도 확인 🏓\n\n"
        "**🤖 AI**\n"
        "• `!ai답변 [질문]` ➡️ AI 답변 (Gemini 3.5 Flash) 🤖\n"
        "• `!번역 [문장]` ➡️ 자동 언어 감지 번역 🌐\n"
        "• `!이미지생성 [프롬프트]` ➡️ AI 이미지 생성 🎨\n"
        "• 💬 *전용 AI 채팅방에선 명령어 없이 말만 걸어도 자동 답변!*\n\n"
        "**🎵 노래**\n"
        "• `!노래재생 [링크] [볼륨] [회수] [배속]` ➡️ 일반 재생 🎵\n"
        "• `/노래재생` ➡️ 세부 설정 재생 (링크, 볼륨, 회수, 배속) 🎵\n"
        "• `!배속 [0.5~2.0]` / `/배속` ➡️ 재생 속도 조절 (예: `!배속 1.4`) ⚡\n"
        "• `!볼륨 [1~100]` / `/볼륨` ➡️ 실시간 볼륨 조절 🔊\n"
        "• `!일시정지` ➡️ 노래 일시정지 ⏸️\n"
        "• `!다시재생` ➡️ 일시정지 해제 ▶️\n"
        "• `!정지` ➡️ 완전히 정지 🛑\n"
        "• `!대기열` / `/대기열` ➡️ 대기열 확인 📜\n\n"
        "**🎙️ 통화방**\n"
        "• `!통화방로그` ➡️ 멤버별 누적 접속 시간 랭킹 📈\n\n"
        "**🛠️ 기타**\n"
        "• `!날씨 [지역명]` ➡️ 실시간 날씨 조회 ⛅\n"
        "• `!dm` / `/dm` ➡️ 선택한 사람에게 DM 보내기 ✉️"
    )
    await ctx.send(msg)


    
    
    
    
    
    
import os
from pathlib import Path
from urllib.parse import quote

import aiohttp
import discord
from discord import app_commands
from dotenv import dotenv_values
from yarl import URL


API_BASE = "https://api.henrikdev.xyz/valorant"
REGION = "kr"
MATCH_LIMIT = 5
API_KEY = os.getenv("HENRIK_API_KEY", "").strip() or (
    dotenv_values(Path(__file__).with_name(".env"), interpolate=False, encoding="utf-8-sig")
    .get("HENRIK_API_KEY") or ""
).strip()


class HenrikError(Exception):
    def __init__(self, status: int):
        self.status = status
        super().__init__(status)


async def fetch_data(session: aiohttp.ClientSession, path: str, data_type: type):
    # 경로의 각 Riot ID 구성 요소는 호출 전에 이미 인코딩한다.
    url = URL(f"{API_BASE}/{path}", encoded=True)
    async with session.get(url, allow_redirects=False) as response:
        if response.status != 200:
            raise HenrikError(response.status)
        payload = await response.json()
        if not isinstance(payload, dict):
            raise HenrikError(502)
        status = payload.get("status", 200)
        if type(status) is not int:
            raise HenrikError(502)
        if status != 200:
            raise HenrikError(status)
        data = payload.get("data")
        if not isinstance(data, data_type):
            raise HenrikError(502)
        return data


def match_result(match: dict, player: dict) -> str:
    team_name = (player.get("team") or "").lower()
    team = (match.get("teams") or {}).get(team_name) or {}
    won, lost = team.get("rounds_won"), team.get("rounds_lost")
    if team.get("has_won") is True:
        return "승리"
    if team.get("has_won") is False:
        if isinstance(won, int) and won == lost and won > 0:
            return "무승부"
        return "패배"
    return "결과 없음"


def build_embed(name: str, tag: str, mmr: dict, matches: list) -> discord.Embed:
    name = mmr.get("name") or name
    tag = mmr.get("tag") or tag
    puuid = mmr.get("puuid")
    riot_id = (name.casefold(), tag.casefold())
    current = mmr.get("current_data") or {}
    tier = current.get("currenttier_patched") or current.get("currenttierpatched") or "언랭크"
    if tier.lower() == "unranked":
        tier = "언랭크"
    rr = current.get("ranking_in_tier")
    rank = f"{tier} · {rr} RR" if rr is not None else tier

    embed = discord.Embed(
        title=discord.utils.escape_markdown(f"{name}#{tag}")[:256],
        colour=0xFF4655,
    )
    embed.add_field(name="현재 랭크", value=rank, inline=False)

    rows = []
    for match in matches[:MATCH_LIMIT]:
        players = (match.get("players") or {}).get("all_players") or []
        for player in players:
            player_puuid = player.get("puuid")
            if puuid and player_puuid:
                if player_puuid == puuid:
                    break
            elif ((player.get("name") or "").casefold(), (player.get("tag") or "").casefold()) == riot_id:
                break
        else:
            continue

        map_name = (match.get("metadata") or {}).get("map") or "맵 정보 없음"
        agent = player.get("character") or "요원 정보 없음"
        stats = player.get("stats") or {}
        scores = (stats.get(key) for key in ("kills", "deaths", "assists"))
        kda = " / ".join(str(score) if score is not None else "–" for score in scores)
        rows.append(f"**{map_name} · {match_result(match, player)}**  |  {agent}  |  K/D/A {kda}")

    embed.add_field(
        name="최근 매치 (최대 5판)",
        value="\n".join(rows) or "표시할 최근 매치 기록이 없습니다.",
        inline=False,
    )
    return embed


@bot.tree.command(name="전적", description="발로란트 현재 랭크와 최근 5판 전적을 조회합니다.")
@app_commands.describe(riot_id="Riot ID를 닉네임#KR1 형식으로 입력하세요.")
async def valorant_stats(interaction: discord.Interaction, riot_id: str):
    name, _, tag = (part.strip() for part in riot_id.partition("#"))
    if not name or not tag or "#" in tag:
        await interaction.response.send_message(
            "Riot ID를 `닉네임#KR1` 형식으로 입력해 주세요.", ephemeral=True
        )
        return
    if not API_KEY:
        await interaction.response.send_message(
            "전적 조회 API 키가 아직 설정되지 않았습니다. 봇 관리자에게 문의해 주세요.",
            ephemeral=True,
        )
        return

    await interaction.response.defer(thinking=True)
    identifier = f"{quote(name, safe='')}/{quote(tag, safe='')}"
    try:
        async with aiohttp.ClientSession(
            headers={"Authorization": API_KEY},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as session:
            mmr = await fetch_data(session, f"v2/mmr/{REGION}/{identifier}", dict)
            try:
                matches = await fetch_data(
                    session, f"v3/matches/{REGION}/{identifier}?size={MATCH_LIMIT}", list
                )
            except HenrikError as error:
                if error.status != 404:
                    raise
                matches = []
    except HenrikError as error:
        message = {
            404: "한국 서버에서 해당 Riot ID를 찾지 못했습니다. 닉네임과 태그를 확인해 주세요.",
            429: "전적 조회 요청 한도에 도달했습니다. 잠시 후 다시 시도해 주세요.",
            401: "전적 조회 API 인증에 실패했습니다. 봇 관리자에게 문의해 주세요.",
            403: "전적 조회 API 접근 권한을 확인해 주세요. 봇 관리자에게 문의해 주세요.",
        }.get(error.status, "발로란트 전적을 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        await interaction.followup.send(message, ephemeral=True)
        return
    except (aiohttp.ClientError, TimeoutError, ValueError):
        await interaction.followup.send(
            "발로란트 전적을 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.", ephemeral=True
        )
        return

    await interaction.followup.send(
        embed=build_embed(name, tag, mmr, matches),
        allowed_mentions=discord.AllowedMentions.none(),
    )


@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: app_commands.AppCommandError):
    original = getattr(error, "original", error)
    if isinstance(original, discord.HTTPException) and original.status == 429:
        print(f"[Discord 429 레이트 리밋] 명령어 '{interaction.command.name if interaction.command else 'unknown'}' 실행 중 429 발생")
        return
    print(f"[슬래시 명령어 오류] {error}")
    try:
        msg = "명령어 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)
    except Exception:
        pass


async def run_bot_with_backoff():
    retry_delays = [60, 120, 300, 600]
    attempt = 0
    while True:
        try:
            async with bot:
                await bot.start(TOKEN)
            break
        except discord.HTTPException as e:
            if e.status == 429:
                delay = retry_delays[min(attempt, len(retry_delays) - 1)]
                attempt += 1
                print(
                    f"[로그인 429 / Cloudflare 제한] Discord API 요청이 일시적으로 차단되었습니다. "
                    f"{delay}초 후 재시도합니다... (시도 {attempt}회)"
                )
                bot.clear()
                await asyncio.sleep(delay)
            else:
                raise


# ==============================================================================
# 🚀 실행
# ==============================================================================
if __name__ == "__main__":
    if not TOKEN:
        print(".env 파일에 DISCORD_TOKEN을 입력해 주세요.")
        sys.exit(1)
    asyncio.run(run_bot_with_backoff())
