// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.
import React, { useState, useEffect } from "react";
import propTypes from "prop-types";
import { Text, IconButton } from "@fluentui/react";
import { convertFileIntoUrl, removeUrlFromEventImageryArray } from "./CreateEditImageLayerHelper";
import { apiPost } from "../util/api";

import ProgressBar from "./OtherComponents/ProgressBar";

// 8 MB chunks, 4 in flight. Must stay below nginx client_max_body_size
// (docker/nginx.conf).
const CHUNK_SIZE = 8 * 1024 * 1024;
const CONCURRENCY = 4;
const CHUNK_RETRIES = 2;

const CreateEditImageLayerFileUploader = ({
  setComponentState,
  componentState,
  file,
  field,
  dataFormat
}) => {
  CreateEditImageLayerFileUploader.propTypes = {
    setComponentState: propTypes.func.isRequired,
    componentState: propTypes.object.isRequired,
    file: propTypes.object.isRequired,
    field: propTypes.string.isRequired,
    dataFormat: propTypes.string
  };

  const [progress, setProgress] = useState("");
  const [fileUrl, setFileUrl] = useState(null);
  useEffect(() => {
    if (file) {
      uploadFile();
    }
    // eslint-disable-next-line
  }, []);

  useEffect(() => {
    if (fileUrl) {
      convertFileIntoUrl(setComponentState, componentState, file, fileUrl, field);
    }

  // eslint-disable-next-line
  }, [fileUrl]);

  const uploadFile = async () => {
    if (!file) return;
    if (!componentState?.projectId) {
      setProgress("Error");
      console.error("Missing projectId while uploading file chunks.");
      return;
    }
    const size = file.value.size;
    const totalChunks = Math.max(1, Math.ceil(size / CHUNK_SIZE));

    const sendChunk = async (index) => {
      const start = index * CHUNK_SIZE;
      const formData = new FormData();
      formData.append("project_id", componentState.projectId);
      formData.append("file_id", file.id);
      formData.append("chunk_number", index);
      formData.append("total_chunks", totalChunks);
      formData.append("chunk", file.value.slice(start, start + CHUNK_SIZE));
      formData.append("action", "add | cancel");
      if (dataFormat) {
        formData.append("data_format", dataFormat);
      }
      let lastError;
      for (let attempt = 0; attempt <= CHUNK_RETRIES; attempt++) {
        try {
          return await apiPost("UploadFileByChunk", formData, true);
        } catch (error) {
          lastError = error;
          await new Promise((r) => setTimeout(r, 500 * (attempt + 1)));
        }
      }
      throw lastError;
    };

    setProgress("Starting");
    let doneBytes = 0;
    const markDone = (index) => {
      doneBytes += Math.min(CHUNK_SIZE, size - index * CHUNK_SIZE);
      setProgress(((doneBytes / size) * 100).toFixed(2));
    };

    try {
      // Chunks 0..n-2 go up in parallel (each is its own staged block on the
      // server). The last chunk is sent only after they all landed, because
      // the server assembles the file when it receives the final chunk.
      let next = 0;
      const lastIndex = totalChunks - 1;
      const worker = async () => {
        while (next < lastIndex) {
          const index = next++;
          await sendChunk(index);
          markDone(index);
        }
      };
      await Promise.all(
        Array.from({ length: Math.min(CONCURRENCY, lastIndex) }, worker)
      );
      const response = await sendChunk(lastIndex);
      markDone(lastIndex);
      setFileUrl(response?.outputUrl || "");
    } catch (error) {
      setProgress("Error");
      console.error("Error uploading file:", error);
    }
  };

  return (
    <React.Fragment>
      <div className="col-12 d-flex flex-column flex-lg-row align-items-start- align-items-lg-center">
        <div className="col flex-grow-1 me-2">
          <Text variant="medium">{file.value.name}</Text>
        </div>
        <div className="col-auto d-flex align-items-center mt-2 mt-lg-0">
          <ProgressBar
            progress={progress}
          />
          <IconButton
            iconProps={{ iconName: "Delete" }}
            onClick={() =>
              removeUrlFromEventImageryArray(
                file.id,
                setComponentState,
                componentState,
                field
              )
            }
          />
        </div>
      </div>
    </React.Fragment>
  );
};

export default CreateEditImageLayerFileUploader;
