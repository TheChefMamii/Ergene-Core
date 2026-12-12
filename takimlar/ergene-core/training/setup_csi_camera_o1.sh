#!/usr/bin/env bash
set -euo pipefail

# T3 Gemstone O1 guvenli ve geri alinabilir CSI kamera (OV5647 / IMX219) kontrol ve kurulum betigi.
# Hicbir sistem paketini yukseltmez, /boot/uEnv.txt degistirmeden once mutlaka yedek alir.
# Kullanim:
#   bash setup_csi_camera_o1.sh --check          (salt-okunur teshis, hicbir seyi degistirmez)
#   sudo bash setup_csi_camera_o1.sh --install-ov5647
#   sudo bash setup_csi_camera_o1.sh --setup-imx219
#   sudo bash setup_csi_camera_o1.sh --revert    (son /boot/uEnv.txt yedegini geri yukler)

MODE="${1:---check}"
UENV="/boot/uEnv.txt"

log() { echo "[ergene-cam] $*"; }

backup_uenv() {
    if [ ! -f "$UENV" ]; then
        log "Hata: $UENV bulunamadi (bu betik T3 Gemstone O1 uzerinde calistirilmalidir)." >&2
        exit 1
    fi
    local ts
    ts="$(date +%Y%m%d_%H%M%S)"
    local bak="${UENV}.ergene_bak.${ts}"
    cp -a "$UENV" "$bak"
    log "Yedek alindi: $bak"
}

append_overlay_safe() {
    local dtbo="$1"
    if grep -q "$dtbo" "$UENV"; then
        log "Overlay zaten $UENV icinde kayitli: $dtbo"
        return 0
    fi
    backup_uenv
    if grep -q "^name_overlays=" "$UENV"; then
        sed -i "s|^name_overlays=\(.*\)|name_overlays=\1 ${dtbo}|" "$UENV"
    else
        echo "name_overlays=${dtbo}" >> "$UENV"
    fi
    log "Overlay eklendi: $dtbo (degisiklik icin reboot gerekir)."
}

run_check() {
    log "=== Salt-Okunur O1 Kamera Teshisi ==="
    log "Kernel: $(uname -r) | Mimari: $(uname -m)"
    if [ -f "$UENV" ]; then
        log "$UENV overlay satirlari:"
        grep -E "overlay|fdt" "$UENV" || true
    else
        log "Bilgi: $UENV yok (O1 karti disinda calisiyor)."
    fi
    log "Yuklu CSI/kamera modulleri:"
    lsmod 2>/dev/null | grep -iE "ov5647|imx219|ov5640|cdns_csi|j721e_csi|uvcvideo" || log "  (yok)"
    log "Mevcut /boot dtbo dosyalari (ov5647 / imx219):"
    find /boot -maxdepth 4 -name "*ov5647*.dtbo" -o -name "*imx219*.dtbo" 2>/dev/null || true
    log "V4L2 cihazlari:"
    if command -v v4l2-ctl >/dev/null 2>&1; then
        v4l2-ctl --list-devices 2>/dev/null || true
    else
        ls -la /dev/video* 2>/dev/null || log "  (/dev/video* bulunamadi)"
    fi
    if command -v gem-camera-setup >/dev/null 2>&1; then
        log "gem-camera-setup mevcut: $(command -v gem-camera-setup)"
    else
        log "Bilgi: gem-camera-setup bu sistemde bulunamadi."
    fi
    log "=== Teshis Tamamlandi (hicbir dosya degistirilmedi) ==="
}

run_revert() {
    local latest
    latest="$(ls -1t "${UENV}.ergene_bak."* 2>/dev/null | head -n 1 || true)"
    if [ -z "$latest" ]; then
        log "Geri yuklenecek yedek bulunamadi (${UENV}.ergene_bak.*)." >&2
        exit 1
    fi
    cp -a "$latest" "$UENV"
    log "Geri yuklendi: $latest -> $UENV (reboot sonrasi aktif olur)."
}

run_install_ov5647() {
    if [ "$(id -u)" -ne 0 ]; then
        log "Lutfen sudo ile calistirin: sudo bash $0 --install-ov5647" >&2
        exit 1
    fi
    log "OV5647 (RPi Camera v1.3) kernel modulu araniyor..."
    if ! modinfo ov5647 >/dev/null 2>&1; then
        if command -v apt-cache >/dev/null 2>&1; then
            local pkg
            pkg="$(apt-cache search kernel-module-ov5647 | awk '{print $1}' | head -n 1 || true)"
            if [ -n "$pkg" ]; then
                log "Paket kurulumu: $pkg"
                apt-get update -qq && apt-get install -y "$pkg"
            else
                log "Uyari: apt deposunda kernel-module-ov5647 bulunamadi."
            fi
        fi
    else
        log "ov5647 kernel modulu zaten kurulu."
    fi

    local dtbo_path
    dtbo_path="$(find /boot -maxdepth 4 -name "*ov5647*.dtbo" 2>/dev/null | head -n 1 || true)"
    if [ -n "$dtbo_path" ]; then
        append_overlay_safe "$(basename "$dtbo_path")"
        log "Kurulum hazir. Yeniden baslatip 'sudo gem-camera-setup' calistirin."
    else
        log "Bilgi: /boot altinda hazir ov5647 .dtbo overlay bulunamadi."
        log "T3 camera-isp-sdk ile uretmek icin:"
        log "  ./camera-isp-sdk new ov5647 --name \"OmniVision OV5647 (RPi Cam v1.3)\" --width 1920 --height 1080 --code SBGGR10_1X10 --fps 30 --dcc-id 5647 --dcc-from imx230"
        log "Alternatif olarak Logitech USB kamera (--camera auto) hicbir overlay gerektirmeden dogrudan calisir."
    fi
}

run_setup_imx219() {
    if [ "$(id -u)" -ne 0 ]; then
        log "Lutfen sudo ile calistirin: sudo bash $0 --setup-imx219" >&2
        exit 1
    fi
    local dtbo_path
    dtbo_path="$(find /boot -maxdepth 4 -name "*csi0-imx219*.dtbo" 2>/dev/null | head -n 1 || true)"
    if [ -z "$dtbo_path" ]; then
        log "Hata: csi0-imx219 .dtbo bulunamadi." >&2
        exit 1
    fi
    append_overlay_safe "$(basename "$dtbo_path")"
    log "IMX219 overlay eklendi. 'sudo reboot' sonrasinda 'sudo gem-camera-setup' calistirin."
}

case "$MODE" in
    --check) run_check ;;
    --install-ov5647) run_install_ov5647 ;;
    --setup-imx219) run_setup_imx219 ;;
    --revert) run_revert ;;
    *)
        log "Bilinmeyen secenek: $MODE (--check | --install-ov5647 | --setup-imx219 | --revert)" >&2
        exit 2
        ;;
esac
