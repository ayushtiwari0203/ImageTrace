import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { validateClientImageFile } from "./components/InvestigatePage";

const mockHealth = {
  status: "ok",
  version: "0.1.0",
  hardware: {
    cuda_available: true,
    device_name: "NVIDIA GeForce RTX 3050 Laptop GPU",
    total_vram_mb: 4095.6,
    free_vram_mb: 3300.0,
    allocated_vram_mb: 0,
    reserved_vram_mb: 0,
    active_device: "cuda",
  },
  models: { restoration_srcnn_2x: "ready" },
  dataset_manifests: {},
};

describe("ImageTrace AI Frontend", () => {
  beforeEach(() => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: RequestInfo | URL) => {
        const s = String(url);
        if (s.includes("/health")) {
          return new Response(JSON.stringify(mockHealth), { status: 200 });
        }
        if (s.includes("/models")) {
          return new Response(
            JSON.stringify({
              hardware: mockHealth.hardware,
              models: [
                {
                  model_id: "restoration_srcnn_2x",
                  model_name: "2x Residual Super-Resolution CNN",
                  task: "restoration",
                  architecture: "ResidualSRNet",
                  version: "1.0.0",
                  dataset_version: "DIV2K_HR_subset_60",
                  training_config: {},
                  evaluation_metrics: { cnn_psnr: 29.1 },
                  status: "ready",
                },
              ],
            }),
            { status: 200 }
          );
        }
        if (s.includes("/experiments")) {
          return new Response(JSON.stringify({ count: 0, experiments: [] }), { status: 200 });
        }
        if (s.includes("/analyses")) {
          return new Response(JSON.stringify({ count: 0, analyses: [] }), { status: 200 });
        }
        return new Response(JSON.stringify({}), { status: 200 });
      })
    );
  });

  it("renders dashboard overview, model center, and investigation upload state", async () => {
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/NVIDIA GeForce RTX 3050 Laptop GPU/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Model Center" }));
    expect(screen.getByText(/2x Residual Super-Resolution CNN/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "New Investigation" }));
    const fileInput = screen.getByLabelText(/Select or drag-and-drop an image file/i) as HTMLInputElement;
    expect(fileInput).toBeInTheDocument();
    expect(fileInput.accept).toContain(".jpg");
    expect(fileInput.accept).toContain(".jpeg");
    expect(fileInput.accept).toContain(".JPG");
    expect(fileInput.accept).toContain(".JPEG");
    expect(screen.getByRole("button", { name: /Run Investigation/i })).toBeDisabled();
  });

  it("accepts .jpg/.jpeg/uppercase variants and rejects unsupported files on drag-and-drop", async () => {
    const fetchMock = vi.mocked(globalThis.fetch);
    fetchMock.mockImplementation(async (url: RequestInfo | URL) => {
      const s = String(url);
      if (s.includes("/images/upload")) {
        return new Response(
          JSON.stringify({
            image_id: "11111111-1111-4111-8111-111111111111",
            original_filename: "sample.jpg",
            detected_format: "JPEG",
            mime_type: "image/jpeg",
            width: 128,
            height: 96,
            file_size_bytes: 1024,
            sha256: "abcdef1234567890abcdef1234567890",
            preview_url: "/api/v1/images/11111111-1111-4111-8111-111111111111/preview",
          }),
          { status: 200 }
        );
      }
      if (s.includes("/health")) return new Response(JSON.stringify(mockHealth), { status: 200 });
      if (s.includes("/models")) return new Response(JSON.stringify({ hardware: mockHealth.hardware, models: [] }), { status: 200 });
      return new Response(JSON.stringify({ count: 0, experiments: [], analyses: [] }), { status: 200 });
    });

    expect(validateClientImageFile(new File(["x"], "a.jpg", { type: "image/jpeg" }))).toBeNull();
    expect(validateClientImageFile(new File(["x"], "a.jpeg", { type: "image/jpeg" }))).toBeNull();
    expect(validateClientImageFile(new File(["x"], "A.JPG", { type: "image/jpg" }))).toBeNull();
    expect(validateClientImageFile(new File(["x"], "A.Jpeg", { type: "" }))).toBeNull();
    expect(validateClientImageFile(new File(["x"], "bad.txt", { type: "text/plain" }))).toMatch(/Unsupported file extension/i);

    render(<App />);
    await waitFor(() => expect(screen.getByText(/NVIDIA GeForce RTX 3050/i)).toBeInTheDocument());
    fireEvent.click(screen.getAllByRole("button", { name: "New Investigation" })[0]);

    const dropzone = screen.getByLabelText(/Select or drag-and-drop an image file/i).closest(".dropzone")!;
    const badFile = new File(["text"], "notes.txt", { type: "text/plain" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [badFile] } });
    expect(await screen.findByText(/Unsupported file extension '\.txt'/i)).toBeInTheDocument();

    const jpgFile = new File(["\xff\xd8\xff"], "sample.jpg", { type: "image/jpeg" });
    fireEvent.drop(dropzone, { dataTransfer: { files: [jpgFile] } });
    await waitFor(() => expect(screen.getByText(/Validated Upload/i)).toBeInTheDocument());
    expect(screen.getByText(/JPEG \(image\/jpeg\)/i)).toBeInTheDocument();
  });
});
