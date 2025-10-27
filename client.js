// Get DOM elements
var dataChannelLog = document.getElementById("data-channel"),
  iceConnectionLog = document.getElementById("ice-connection-state"),
  iceGatheringLog = document.getElementById("ice-gathering-state"),
  signalingLog = document.getElementById("signaling-state"),
  statsDisplay = document.getElementById("stats-display");

// Peer connection
var pc = null;

// Data channel
var dc = null,
  dcInterval = null;

// Stats update interval
var statsUpdateInterval = null;

// Initialize range sliders with value display
function initRangeSliders() {
  const ranges = {
    "detection-skip": "detection-skip-value",
    "downscale-factor": "downscale-factor-value",
  };

  for (const [sliderId, valueId] of Object.entries(ranges)) {
    const slider = document.getElementById(sliderId);
    const valueDisplay = document.getElementById(valueId);

    slider.addEventListener("input", function () {
      let value = this.value;
      if (sliderId === "downscale-factor") {
        value = parseFloat(value).toFixed(2);
      }
      valueDisplay.textContent = value;
    });
  }
}

async function uploadSourceFace() {
  const fileInput = document.getElementById("source-face");
  const statusDiv = document.getElementById("face-upload-status");

  if (!fileInput.files || fileInput.files.length === 0) {
    showStatus(statusDiv, "Please select an image file", "error");
    return;
  }

  const formData = new FormData();
  formData.append("face_image", fileInput.files[0]);

  try {
    showStatus(statusDiv, "Uploading face...", "alert");

    const response = await fetch("/upload_face", {
      method: "POST",
      body: formData,
    });

    const result = await response.json();

    if (result.success) {
      showStatus(statusDiv, "✓ Face uploaded successfully!", "success");
    } else {
      showStatus(statusDiv, "✗ " + result.error, "error");
    }
  } catch (error) {
    showStatus(statusDiv, "✗ Upload failed: " + error.message, "error");
  }
}

function showStatus(element, message, type) {
  element.innerHTML = `<div class="alert ${type}">${message}</div>`;
  setTimeout(() => {
    if (type !== "success") return;
    element.innerHTML = "";
  }, 5000);
}

function createPeerConnection() {
  var config = {
    sdpSemantics: "unified-plan",
  };

  if (document.getElementById("use-stun").checked) {
    config.iceServers = [{ urls: ["stun:stun.l.google.com:19302"] }];
  }

  pc = new RTCPeerConnection(config);

  // Register listeners
  pc.addEventListener(
    "icegatheringstatechange",
    () => {
      iceGatheringLog.textContent = pc.iceGatheringState;
    },
    false
  );
  iceGatheringLog.textContent = pc.iceGatheringState;

  pc.addEventListener(
    "iceconnectionstatechange",
    () => {
      iceConnectionLog.textContent = pc.iceConnectionState;
    },
    false
  );
  iceConnectionLog.textContent = pc.iceConnectionState;

  pc.addEventListener(
    "signalingstatechange",
    () => {
      signalingLog.textContent = pc.signalingState;
    },
    false
  );
  signalingLog.textContent = pc.signalingState;

  // Connect audio / video
  pc.addEventListener("track", (evt) => {
    if (evt.track.kind == "video") {
      document.getElementById("video").srcObject = evt.streams[0];
      document.getElementById("media-card").style.display = "block";
    } else {
      document.getElementById("audio").srcObject = evt.streams[0];
    }
  });

  return pc;
}

function enumerateInputDevices() {
  const populateSelect = (select, devices) => {
    let counter = 1;
    devices.forEach((device) => {
      const option = document.createElement("option");
      option.value = device.deviceId;
      option.text = device.label || "Device #" + counter;
      select.appendChild(option);
      counter += 1;
    });
  };

  navigator.mediaDevices
    .enumerateDevices()
    .then((devices) => {
      populateSelect(
        document.getElementById("audio-input"),
        devices.filter((device) => device.kind == "audioinput")
      );
      populateSelect(
        document.getElementById("video-input"),
        devices.filter((device) => device.kind == "videoinput")
      );
    })
    .catch((e) => {
      alert(e);
    });
}

function getProcessingParams() {
  return {
    face_timeout_ms: parseInt(document.getElementById("face-timeout").value),
    face_enhancement: document.getElementById("face-enhancement").checked,
    detection_skip_frames: parseInt(
      document.getElementById("detection-skip").value
    ),
    downscale_factor: parseFloat(
      document.getElementById("downscale-factor").value
    ),
  };
}

function negotiate() {
  return pc
    .createOffer()
    .then((offer) => {
      return pc.setLocalDescription(offer);
    })
    .then(() => {
      // Wait for ICE gathering to complete
      return new Promise((resolve) => {
        if (pc.iceGatheringState === "complete") {
          resolve();
        } else {
          function checkState() {
            if (pc.iceGatheringState === "complete") {
              pc.removeEventListener("icegatheringstatechange", checkState);
              resolve();
            }
          }
          pc.addEventListener("icegatheringstatechange", checkState);
        }
      });
    })
    .then(() => {
      var offer = pc.localDescription;
      document.getElementById("offer-sdp").textContent = offer.sdp;

      // Include processing parameters in the offer
      const params = getProcessingParams();

      return fetch("/offer", {
        body: JSON.stringify({
          sdp: offer.sdp,
          type: offer.type,
          ...params,
        }),
        headers: {
          "Content-Type": "application/json",
        },
        method: "POST",
      });
    })
    .then((response) => {
      return response.json();
    })
    .then((answer) => {
      document.getElementById("answer-sdp").textContent = answer.sdp;
      return pc.setRemoteDescription(answer);
    })
    .catch((e) => {
      alert(e);
    });
}

function displayStats(stats) {
  if (!stats) return;

  let html = "";

  // Face stats
  if (stats.face) {
    html +=
      '<div style="margin-bottom: 15px;"><strong style="color: #667eea;">FACE PROCESSING</strong></div>';
    html += `<div class="stats-row"><span>Frames Processed:</span><span>${
      stats.face.frames_processed || 0
    }</span></div>`;
    html += `<div class="stats-row"><span>Frames Swapped:</span><span>${
      stats.face.frames_swapped || 0
    }</span></div>`;
    html += `<div class="stats-row"><span>Frames Skipped:</span><span>${
      stats.face.frames_skipped || 0
    }</span></div>`;
    html += `<div class="stats-row"><span>Frames Timeout:</span><span>${
      stats.face.frames_timeout || 0
    }</span></div>`;
    html += `<div class="stats-row"><span>Avg Process Time:</span><span>${(
      stats.face.avg_process_time_ms || 0
    ).toFixed(2)}ms</span></div>`;
    html += `<div class="stats-row"><span>Last Process Time:</span><span>${(
      stats.face.last_process_time_ms || 0
    ).toFixed(2)}ms</span></div>`;
  }

  // Config
  if (stats.config) {
    html +=
      '<div style="margin: 15px 0;"><strong style="color: #667eea;">CURRENT CONFIG</strong></div>';
    html += `<div class="stats-row"><span>Face Timeout:</span><span>${stats.config.face_timeout_ms}ms</span></div>`;
    html += `<div class="stats-row"><span>Face Enhancement:</span><span>${
      stats.config.face_enhancement ? "ON" : "OFF"
    }</span></div>`;
    html += `<div class="stats-row"><span>Detection Skip:</span><span>${stats.config.detection_skip_frames}</span></div>`;
    html += `<div class="stats-row"><span>Downscale Factor:</span><span>${stats.config.downscale_factor}</span></div>`;
  }

  statsDisplay.innerHTML = html;
}

function start() {
  document.getElementById("start").classList.add("hidden");

  pc = createPeerConnection();

  var time_start = null;

  const current_stamp = () => {
    if (time_start === null) {
      time_start = new Date().getTime();
      return 0;
    } else {
      return new Date().getTime() - time_start;
    }
  };

  if (document.getElementById("use-datachannel").checked) {
    dc = pc.createDataChannel("chat", { ordered: true });

    dc.addEventListener("close", () => {
      clearInterval(dcInterval);
      dataChannelLog.textContent += "- DataChannel closed\n";
      if (statsUpdateInterval) {
        clearInterval(statsUpdateInterval);
      }
    });

    dc.addEventListener("open", () => {
      dataChannelLog.textContent += "- DataChannel opened\n";

      // Ping interval
      dcInterval = setInterval(() => {
        var message = "ping " + current_stamp();
        dc.send(message);
      }, 1000);

      // Request stats regularly
      statsUpdateInterval = setInterval(() => {
        if (dc.readyState === "open") {
          dc.send("get_stats");
        }
      }, 2000);
    });

    dc.addEventListener("message", (evt) => {
      if (evt.data.substring(0, 4) === "pong") {
        var elapsed_ms = current_stamp() - parseInt(evt.data.substring(5), 10);
        dataChannelLog.textContent =
          `RTT: ${elapsed_ms}ms\n` + dataChannelLog.textContent;

        // Keep log short
        const lines = dataChannelLog.textContent.split("\n");
        if (lines.length > 20) {
          dataChannelLog.textContent = lines.slice(0, 20).join("\n");
        }
      } else {
        // Try to parse as stats JSON
        try {
          const stats = JSON.parse(evt.data);
          displayStats(stats);
        } catch (e) {
          // Not JSON, just log it
          dataChannelLog.textContent =
            evt.data + "\n" + dataChannelLog.textContent;
        }
      }
    });
  }

  // Build media constraints
  const constraints = {
    audio: false,
    video: false,
  };

  if (document.getElementById("use-audio").checked) {
    const audioConstraints = {};
    const device = document.getElementById("audio-input").value;
    if (device) {
      audioConstraints.deviceId = { exact: device };
    }
    constraints.audio = Object.keys(audioConstraints).length
      ? audioConstraints
      : true;
  }

  if (document.getElementById("use-video").checked) {
    const videoConstraints = {};
    const device = document.getElementById("video-input").value;
    if (device) {
      videoConstraints.deviceId = { exact: device };
    }
    const resolution = document.getElementById("video-resolution").value;
    if (resolution) {
      const dimensions = resolution.split("x");
      videoConstraints.width = parseInt(dimensions[0], 0);
      videoConstraints.height = parseInt(dimensions[1], 0);
    }
    constraints.video = Object.keys(videoConstraints).length
      ? videoConstraints
      : true;
  }

  // Acquire media and start negotiation
  if (constraints.audio || constraints.video) {
    navigator.mediaDevices.getUserMedia(constraints).then(
      (stream) => {
        stream.getTracks().forEach((track) => {
          pc.addTrack(track, stream);
        });
        return negotiate();
      },
      (err) => {
        alert("Could not acquire media: " + err);
      }
    );
  } else {
    negotiate();
  }

  document.getElementById("stop").classList.remove("hidden");
}

function stop() {
  document.getElementById("stop").classList.add("hidden");
  document.getElementById("media-card").style.display = "none";

  // Close data channel
  if (dc) {
    dc.close();
  }

  if (dcInterval) {
    clearInterval(dcInterval);
  }

  if (statsUpdateInterval) {
    clearInterval(statsUpdateInterval);
  }

  // Close transceivers
  if (pc.getTransceivers) {
    pc.getTransceivers().forEach((transceiver) => {
      if (transceiver.stop) {
        transceiver.stop();
      }
    });
  }

  // Close local audio / video
  pc.getSenders().forEach((sender) => {
    if (sender.track) {
      sender.track.stop();
    }
  });

  // Close peer connection
  setTimeout(() => {
    pc.close();
    document.getElementById("start").classList.remove("hidden");
  }, 500);
}

// Initialize on load
initRangeSliders();
enumerateInputDevices();
