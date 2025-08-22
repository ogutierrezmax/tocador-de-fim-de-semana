import os
import datetime
import threading
import pygame
import glob
from pathlib import Path
import time
import subprocess
import sys
import webbrowser
from urllib.parse import urlparse, parse_qs
import tempfile
import yt_dlp
import json
import hashlib
import shutil
import numpy as np
from scipy.io import wavfile
import librosa
import soundfile as sf


class AudioNormalizer:
    """Sistema de normalização de áudio com análise de ganho"""

    def __init__(self, target_lufs=-23.0, max_peak=-1.0):
        """
        target_lufs: Nível LUFS alvo (-23 é padrão broadcast)
        max_peak: Pico máximo permitido em dB
        """
        self.target_lufs = target_lufs
        self.max_peak = max_peak
        self.cache_folder = os.path.join(os.path.dirname(__file__), "normalized_cache")
        os.makedirs(self.cache_folder, exist_ok=True)

    def analyze_audio_loudness(self, audio_path):
        """Analisa o loudness do áudio usando librosa"""
        try:
            # Carrega o áudio
            y, sr = librosa.load(audio_path, sr=None)

            # Calcula RMS (Root Mean Square) como proxy para loudness
            rms = librosa.feature.rms(y=y)[0]
            avg_rms = np.mean(rms)

            # Converte RMS para dB
            loudness_db = 20 * np.log10(avg_rms + 1e-10)  # +1e-10 para evitar log(0)

            # Calcula pico
            peak_db = 20 * np.log10(np.max(np.abs(y)) + 1e-10)

            return {
                "loudness_db": loudness_db,
                "peak_db": peak_db,
                "rms": avg_rms,
                "duration": len(y) / sr,
            }

        except Exception as e:
            print(f"❌ Erro ao analisar áudio {audio_path}: {e}")
            return None

    def calculate_normalization_gain(self, audio_info):
        """Calcula o ganho necessário para normalização"""
        if not audio_info:
            return 0.0

        # Diferença entre o loudness atual e o alvo
        gain_db = self.target_lufs - audio_info["loudness_db"]

        # Verifica se o ganho não causaria clipping
        new_peak = audio_info["peak_db"] + gain_db
        if new_peak > self.max_peak:
            # Limita o ganho para não exceder o pico máximo
            gain_db = self.max_peak - audio_info["peak_db"]

        return gain_db

    def normalize_audio_file(self, input_path, output_path=None, gain_db=None):
        """Normaliza um arquivo de áudio aplicando ganho"""
        try:
            if output_path is None:
                # Gera nome do arquivo normalizado
                base_name = os.path.splitext(os.path.basename(input_path))[0]
                output_path = os.path.join(
                    self.cache_folder, f"{base_name}_normalized.wav"
                )

            # Se já existe arquivo normalizado, retorna
            if os.path.exists(output_path):
                return output_path

            # Carrega áudio
            y, sr = librosa.load(input_path, sr=None)

            # Se ganho não foi fornecido, calcula automaticamente
            if gain_db is None:
                audio_info = self.analyze_audio_loudness(input_path)
                gain_db = self.calculate_normalization_gain(audio_info)

            # Aplica ganho
            if gain_db != 0:
                gain_linear = 10 ** (gain_db / 20)  # Converte dB para linear
                y_normalized = y * gain_linear

                # Limita para evitar clipping
                y_normalized = np.clip(y_normalized, -1.0, 1.0)
            else:
                y_normalized = y

            # Salva arquivo normalizado
            sf.write(output_path, y_normalized, sr)

            print(
                f"🔧 Normalizado: {os.path.basename(input_path)} (ganho: {gain_db:.1f}dB)"
            )
            return output_path

        except Exception as e:
            print(f"❌ Erro ao normalizar {input_path}: {e}")
            return input_path  # Retorna arquivo original em caso de erro


class PersistentAudioCache:
    """Sistema de cache persistente para áudios baixados - Pasta local"""

    def __init__(self, cache_folder=None):
        # Define pasta de cache na pasta do programa
        if cache_folder is None:
            # Obter o diretório onde o script está localizado
            script_dir = os.path.dirname(os.path.abspath(__file__))
            self.cache_folder = os.path.join(script_dir, "cache")
        else:
            self.cache_folder = cache_folder

        self.metadata_file = os.path.join(self.cache_folder, "cache_metadata.json")

        # Cria as pastas se não existirem
        os.makedirs(self.cache_folder, exist_ok=True)

        # Carrega metadados do cache
        self.metadata = self._load_metadata()

    def _load_metadata(self):
        """Carrega metadados do cache do arquivo JSON"""
        try:
            if os.path.exists(self.metadata_file):
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            print(f"⚠️ Erro ao carregar metadados do cache: {e}")

        return {}

    def _save_metadata(self):
        """Salva metadados do cache no arquivo JSON"""
        try:
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ Erro ao salvar metadados do cache: {e}")

    def _get_url_hash(self, url):
        """Gera hash único para a URL"""
        return hashlib.md5(url.encode("utf-8")).hexdigest()

    def get_cached_file(self, url, video_id=None):
        """Verifica se o arquivo está em cache e retorna o caminho"""
        url_hash = self._get_url_hash(url)

        # Verifica nos metadados se existe entrada para esta URL
        if url_hash in self.metadata:
            cache_info = self.metadata[url_hash]
            file_path = cache_info.get("file_path")

            # Verifica se o arquivo ainda existe
            if file_path and os.path.exists(file_path):
                # Atualiza timestamp de último acesso (sem expiração)
                self.metadata[url_hash]["last_accessed"] = time.time()
                self._save_metadata()
                return file_path
            else:
                # Remove entrada inválida dos metadados
                del self.metadata[url_hash]
                self._save_metadata()

        return None

    def add_to_cache(self, url, file_path, video_id=None, title=None):
        """Adiciona arquivo ao cache com metadados"""
        url_hash = self._get_url_hash(url)

        # Gera nome do arquivo baseado no hash da URL
        file_extension = os.path.splitext(file_path)[1]
        cache_filename = f"{url_hash}{file_extension}"
        cache_file_path = os.path.join(self.cache_folder, cache_filename)

        try:
            # Copia arquivo para o cache se não for o mesmo caminho
            if file_path != cache_file_path:
                shutil.copy2(file_path, cache_file_path)

            # Adiciona metadados (sem limitação de tempo)
            self.metadata[url_hash] = {
                "url": url,
                "video_id": video_id,
                "title": title or f"Audio_{video_id or url_hash}",
                "file_path": cache_file_path,
                "created_at": time.time(),
                "last_accessed": time.time(),
                "file_size": os.path.getsize(cache_file_path),
            }

            self._save_metadata()
            return cache_file_path

        except Exception as e:
            print(f"❌ Erro ao adicionar arquivo ao cache: {e}")
            return None

    def get_cache_stats(self):
        """Retorna estatísticas do cache"""
        total_files = len(self.metadata)
        total_size = sum(info.get("file_size", 0) for info in self.metadata.values())
        total_size_mb = total_size / (1024 * 1024)

        return {
            "total_files": total_files,
            "total_size_mb": round(total_size_mb, 2),
            "cache_folder": self.cache_folder,
        }

    def clear_cache(self):
        """Limpa todo o cache manualmente"""
        try:
            for url_hash, info in self.metadata.items():
                file_path = info.get("file_path")
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)

            self.metadata.clear()
            self._save_metadata()
            print("🗑️ Cache completamente limpo")

        except Exception as e:
            print(f"❌ Erro ao limpar cache: {e}")

    def list_cached_files(self):
        """Lista todos os arquivos em cache com informações básicas"""
        if not self.metadata:
            print("📂 Cache vazio")
            return

        print(f"📋 Arquivos em cache ({len(self.metadata)} total):")

        for i, (url_hash, info) in enumerate(self.metadata.items(), 1):
            title = info.get("title", "Sem título")
            file_size = info.get("file_size", 0) / (1024 * 1024)  # MB
            print(f"   {i}. {title[:60]} ({file_size:.1f} MB)")

    def remove_cached_file_by_index(self, index):
        """Remove arquivo do cache por índice da lista"""
        if not self.metadata:
            print("❌ Cache vazio")
            return False

        url_hashes = list(self.metadata.keys())
        if 1 <= index <= len(url_hashes):
            url_hash = url_hashes[index - 1]
            info = self.metadata[url_hash]
            file_path = info.get("file_path")
            title = info.get("title", "Sem título")

            try:
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)
                del self.metadata[url_hash]
                self._save_metadata()
                print(f"🗑️ Arquivo removido: {title}")
                return True
            except Exception as e:
                print(f"❌ Erro ao remover arquivo: {e}")
                return False
        else:
            print(f"❌ Índice inválido. Use um número entre 1 e {len(url_hashes)}")
            return False


class WeekendAudioPlayer:
    def __init__(
        self,
        playback_folder="playback",
        message_folder="message",
        active_days=None,
        enable_normalization=True,
        target_lufs=-23.0,
    ):
        self.playback_folder = playback_folder
        self.message_folder = message_folder
        self.supported_formats = [".mp3", ".wav", ".ogg", ".m4a", ".url"]

        # Sistema de normalização
        self.enable_normalization = enable_normalization
        if self.enable_normalization:
            self.normalizer = AudioNormalizer(target_lufs=target_lufs)
            print(f"🔧 Normalização automática ativa (alvo: {target_lufs} LUFS)")
        else:
            self.normalizer = None
            print("🔇 Normalização desabilitada")

        # Inicializa o sistema de cache persistente local
        self.audio_cache = PersistentAudioCache()

        # Array com os dias da semana
        self.weekdays = [
            "Segunda-feira",
            "Terça-feira",
            "Quarta-feira",
            "Quinta-feira",
            "Sexta-feira",
            "Sábado",
            "Domingo",
        ]

        # Dias ativos (se não especificado, todos os dias)
        if active_days is None:
            self.active_days = list(range(7))  # 0-6 (todos os dias)
        else:
            self.active_days = active_days

        pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.mixer.init()

        # Reserva canais específicos para cada pasta
        pygame.mixer.set_num_channels(8)
        self.playback_channel = 0
        self.message_channel = 1

    def read_url_file(self, url_file_path):
        """Lê o arquivo .url e extrai a URL do YouTube"""
        try:
            with open(url_file_path, "r", encoding="utf-8") as file:
                content = file.read()

            # Procura pela linha que contém URL=
            for line in content.split("\n"):
                if line.startswith("URL="):
                    return line.replace("URL=", "").strip()

            return None
        except Exception as e:
            print(f"❌ Erro ao ler arquivo .url: {e}")
            return None

    def is_youtube_url(self, url):
        """Verifica se a URL é do YouTube"""
        if not url:
            return False
        parsed = urlparse(url)
        return "youtube.com" in parsed.netloc or "youtu.be" in parsed.netloc

    def get_youtube_video_id(self, url):
        """Extrai o ID do vídeo do YouTube da URL"""
        if "youtu.be/" in url:
            return url.split("youtu.be/")[1].split("?")[0]
        elif "watch?v=" in url:
            return url.split("watch?v=")[1].split("&")[0]
        return None

    def download_youtube_audio(self, url, filename):
        """Baixa o áudio do YouTube usando yt-dlp com cache persistente local"""
        video_id = self.get_youtube_video_id(url)
        if not video_id:
            print(f"❌ Não foi possível extrair ID do vídeo: {url}")
            return None

        # Verifica se já existe no cache persistente
        cached_file = self.audio_cache.get_cached_file(url, video_id)
        if cached_file:
            print(f"💾 Usando áudio do cache local: {filename}")
            return cached_file

        try:
            print(f"⬇️ Baixando áudio do YouTube: {filename}")

            # Cria pasta temporária para download
            temp_download_folder = os.path.join(
                tempfile.gettempdir(), f"yt_download_{int(time.time())}"
            )
            os.makedirs(temp_download_folder, exist_ok=True)

            ydl_opts = {
                "format": "bestaudio/best",
                "outtmpl": os.path.join(temp_download_folder, f"{video_id}.%(ext)s"),
                "postprocessors": [
                    {
                        "key": "FFmpegExtractAudio",
                        "preferredcodec": "mp3",
                        "preferredquality": "192",
                    }
                ],
                "quiet": True,
                "no_warnings": True,
            }

            # Baixa o arquivo
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                video_title = info.get("title", filename)

            # Procura o arquivo baixado
            temp_file_path = os.path.join(temp_download_folder, f"{video_id}.mp3")

            if os.path.exists(temp_file_path):
                # Adiciona ao cache persistente local
                cached_path = self.audio_cache.add_to_cache(
                    url, temp_file_path, video_id, video_title
                )

                # Remove arquivo temporário
                try:
                    shutil.rmtree(temp_download_folder)
                except:
                    pass

                if cached_path:
                    print(f"✅ Áudio baixado e salvo no cache local: {filename}")
                    return cached_path
                else:
                    print(f"⚠️ Áudio baixado mas não foi possível cachear: {filename}")
                    return temp_file_path
            else:
                print(f"❌ Arquivo não encontrado após download: {filename}")
                return None

        except Exception as e:
            print(f"❌ Erro ao baixar áudio do YouTube {filename}: {e}")
            return None

    def normalize_audio_if_enabled(self, audio_path):
        """Normaliza o áudio se a funcionalidade estiver ativa"""
        if not self.enable_normalization or not self.normalizer:
            return audio_path

        try:
            # Analisa o áudio
            audio_info = self.normalizer.analyze_audio_loudness(audio_path)
            if audio_info:
                print(
                    f"📊 Loudness: {audio_info['loudness_db']:.1f}dB, Pico: {audio_info['peak_db']:.1f}dB"
                )

                # Normaliza se necessário
                normalized_path = self.normalizer.normalize_audio_file(audio_path)
                return normalized_path
            else:
                return audio_path

        except Exception as e:
            print(f"⚠️ Erro na normalização, usando áudio original: {e}")
            return audio_path

    def play_youtube_audio(self, url_file_path, channel):
        """Baixa e toca o áudio do YouTube com normalização"""
        try:
            url = self.read_url_file(url_file_path)
            if not url or not self.is_youtube_url(url):
                print(f"❌ URL inválida ou não é do YouTube: {url_file_path}")
                return False

            filename = os.path.basename(url_file_path)

            # Baixa o áudio (ou usa cache)
            audio_path = self.download_youtube_audio(url, filename)
            if not audio_path:
                # Fallback: abre no navegador se não conseguir baixar
                print(f"🎬 Abrindo no navegador como fallback: {filename}")
                webbrowser.open(url)
                time.sleep(3)
                return True

            # Normaliza o áudio se ativo
            normalized_path = self.normalize_audio_if_enabled(audio_path)

            # Toca o áudio
            sound = pygame.mixer.Sound(normalized_path)
            channel.play(sound)

            # Aguarda terminar
            while channel.get_busy():
                pygame.time.wait(100)

            return True

        except Exception as e:
            print(f"❌ Erro ao processar YouTube: {e}")
            return False

    def create_folders_if_not_exist(self):
        """Cria as pastas se elas não existirem"""
        folders_created = []

        for folder in [self.playback_folder, self.message_folder]:
            if not os.path.exists(folder):
                try:
                    os.makedirs(folder)
                    folders_created.append(folder)
                    print(f"📁 Pasta '{folder}' criada com sucesso!")
                except OSError as e:
                    print(f"❌ Erro ao criar pasta '{folder}': {e}")
            else:
                print(f"📁 Pasta '{folder}' já existe")

        if folders_created:
            print(f"✅ {len(folders_created)} pasta(s) criada(s) na primeira execução")
            print("💡 Adicione seus arquivos de áudio nas pastas e execute novamente!")

        return folders_created

    def get_audio_files(self, folder):
        """Obtém todos os arquivos de áudio de uma pasta específica"""
        audio_files = []

        if not os.path.exists(folder):
            print(f"❌ Pasta '{folder}' não encontrada!")
            return audio_files

        for ext in self.supported_formats:
            pattern = os.path.join(folder, f"*{ext}")
            audio_files.extend(glob.glob(pattern, recursive=False))

        # Ordena os arquivos para garantir uma sequência consistente
        audio_files.sort()
        return audio_files

    def play_folder_sequence(self, folder_name, audio_files, channel_id):
        """Toca os áudios de uma pasta em sequência (incluindo YouTube) com normalização"""
        if not audio_files:
            print(f"📁 Pasta '{folder_name}': Nenhum arquivo encontrado")
            return

        print(f"📁 Pasta '{folder_name}': {len(audio_files)} arquivo(s) encontrado(s)")

        channel = pygame.mixer.Channel(channel_id)

        for i, audio_file in enumerate(audio_files, 1):
            try:
                filename = os.path.basename(audio_file)
                file_ext = os.path.splitext(audio_file)[1].lower()

                # Se for arquivo .url (atalho do YouTube)
                if file_ext == ".url":
                    print(
                        f"🎬 [{folder_name}] Processando YouTube ({i}/{len(audio_files)}): {filename}"
                    )
                    self.play_youtube_audio(audio_file, channel)

                # Se for arquivo de áudio normal
                else:
                    print(
                        f"🎵 [{folder_name}] Tocando ({i}/{len(audio_files)}): {filename}"
                    )

                    # Normaliza o áudio se ativo
                    normalized_audio = self.normalize_audio_if_enabled(audio_file)

                    sound = pygame.mixer.Sound(normalized_audio)
                    channel.play(sound)

                    # Aguarda o áudio atual terminar antes de tocar o próximo
                    while channel.get_busy():
                        pygame.time.wait(100)

                # Pequena pausa entre os arquivos da mesma pasta
                if i < len(audio_files):
                    time.sleep(0.5)

            except pygame.error as e:
                filename = os.path.basename(audio_file)
                print(f"❌ [{folder_name}] Erro ao tocar {filename}: {e}")
                continue
            except Exception as e:
                filename = os.path.basename(audio_file)
                print(f"❌ [{folder_name}] Erro geral com {filename}: {e}")
                continue

        print(f"✅ [{folder_name}] Sequência finalizada!")

    def play_both_folders_simultaneously(self):
        """Toca as duas pastas simultaneamente (cada uma em sequência)"""
        playback_files = self.get_audio_files(self.playback_folder)
        message_files = self.get_audio_files(self.message_folder)

        if not playback_files and not message_files:
            print("❌ Nenhum arquivo de áudio encontrado em ambas as pastas!")
            return

        print("🔊 Iniciando reprodução simultânea das pastas...")
        print("-" * 50)

        threads = []

        # Thread para a pasta playback
        if playback_files:
            playback_thread = threading.Thread(
                target=self.play_folder_sequence,
                args=("playback", playback_files, self.playback_channel),
            )
            threads.append(playback_thread)

        # Thread para a pasta message
        if message_files:
            message_thread = threading.Thread(
                target=self.play_folder_sequence,
                args=("message", message_files, self.message_channel),
            )
            threads.append(message_thread)

        # Inicia todas as threads simultaneamente
        for thread in threads:
            thread.start()

        # Aguarda todas as threads terminarem
        for thread in threads:
            thread.join()

        print("-" * 50)
        print("✅ Reprodução de todas as pastas finalizada!")

    def should_play_today(self):
        """Verifica se deve tocar no dia atual baseado no array de dias ativos"""
        today_index = datetime.datetime.now().weekday()
        return today_index in self.active_days

    def get_active_days_names(self):
        """Retorna os nomes dos dias ativos"""
        return [self.weekdays[day] for day in self.active_days]

    def get_current_day_name(self):
        """Retorna o nome do dia atual usando o array de dias"""
        today_index = datetime.datetime.now().weekday()
        return self.weekdays[today_index]

    def show_cache_stats(self):
        """Mostra estatísticas do cache"""
        stats = self.audio_cache.get_cache_stats()
        print(
            f"💾 Cache local: {stats['total_files']} arquivo(s), {stats['total_size_mb']} MB"
        )
        print(f"📂 Local: {stats['cache_folder']}")

    def run(self):
        """Função principal do programa"""
        current_day = self.get_current_day_name()
        active_days_names = self.get_active_days_names()

        print(f"🕐 Hoje é {current_day}")
        print(f"📅 Dias configurados para tocar: {', '.join(active_days_names)}")

        # Mostra estatísticas do cache
        self.show_cache_stats()

        # Cria as pastas se não existirem
        folders_created = self.create_folders_if_not_exist()

        # Se pastas foram criadas, para por aqui na primeira execução
        if folders_created:
            return

        # Verifica se deve tocar hoje
        if self.should_play_today():
            print("✅ Hoje é dia de tocar os áudios!")
            print("🔊 Iniciando reprodução dos áudios...")
            self.play_both_folders_simultaneously()
        else:
            print("😴 Hoje não é dia de tocar os áudios!")


def check_dependencies():
    """Verifica se as dependências estão instaladas"""
    missing_deps = []

    try:
        import yt_dlp
    except ImportError:
        missing_deps.append("yt-dlp")

    try:
        import pygame
    except ImportError:
        missing_deps.append("pygame")

    try:
        import librosa
    except ImportError:
        missing_deps.append("librosa")

    try:
        import soundfile
    except ImportError:
        missing_deps.append("soundfile")

    try:
        import scipy
    except ImportError:
        missing_deps.append("scipy")

    if missing_deps:
        print("❌ Dependências faltando:")
        for dep in missing_deps:
            print(f"   • {dep}")
        print("\n💡 Para instalar:")
        print("pip install yt-dlp pygame librosa soundfile scipy numpy")
        return False

    return True


def main():
    """Função principal"""
    print("=" * 70)
    print("🎵 TOCADOR DE ÁUDIO DUPLO + YOUTUBE + NORMALIZAÇÃO AUTOMÁTICA 🎵")
    print("=" * 70)
    print("📁 Pastas monitoradas:")
    print("   • 'playback' - áudios tocam em sequência")
    print("   • 'message' - áudios tocam em sequência")
    print("🔄 As duas pastas tocam SIMULTANEAMENTE")
    print("📅 Dias configuráveis para reprodução")
    print("🎬 YouTube integrado - baixa e salva localmente")
    print("🔧 Normalização automática de volume (LUFS)")
    print("🎵 Formatos suportados: MP3, WAV, OGG, M4A, URL")
    print("💾 Cache permanente na pasta do programa")
    print("🚫 Arquivos nunca expiram automaticamente")
    print("=" * 70)

    # Verifica dependências
    if not check_dependencies():
        return

    # CONFIGURAÇÃO DOS DIAS DA SEMANA PARA TOCAR
    dias_para_tocar = [4, 5, 6]  # Sexta, Sábado e Domingo

    # Você pode alterar os caminhos das pastas aqui
    pasta_playback = "playback"
    pasta_message = "message"

    # CONFIGURAÇÕES DE NORMALIZAÇÃO
    ativar_normalizacao = True  # True para ativar, False para desativar
    nivel_lufs_alvo = -23.0  # -23 LUFS é padrão broadcast, -16 é mais alto

    player = WeekendAudioPlayer(
        pasta_playback,
        pasta_message,
        dias_para_tocar,
        enable_normalization=ativar_normalizacao,
        target_lufs=nivel_lufs_alvo,
    )

    try:
        player.run()
    except KeyboardInterrupt:
        print("\n⏹️  Reprodução interrompida pelo usuário!")
    except Exception as e:
        print(f"❌ Erro inesperado: {e}")
    finally:
        pygame.mixer.quit()
        print("👋 Programa finalizado!")


if __name__ == "__main__":
    main()
