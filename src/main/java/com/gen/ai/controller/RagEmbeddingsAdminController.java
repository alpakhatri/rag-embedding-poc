package com.gen.ai.controller;

import com.gen.ai.service.RagEmbeddingsAdminService;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

@Slf4j
@RestController
@RequestMapping("/api/admin")
@CrossOrigin(origins = "*")
@RequiredArgsConstructor
public class RagEmbeddingsAdminController {

    private final RagEmbeddingsAdminService ragAdminService;

    /**
     * Uploads a document and stores chunked content and corresponding enmbedding vectors in Chroma collection.
     */    
    @PostMapping(value = "/rag/upload", consumes = "multipart/form-data")
    public ResponseEntity<String> uploadDocument(@RequestParam("file") MultipartFile file) {
        log.info("Received upload request for file: {}", file.getOriginalFilename());
        String result = ragAdminService.indexDocument(file);
        return ResponseEntity.ok(result);
    }

    /**
     * Delete the entire Chroma collection (full reset of knowledge base).
     */
    @DeleteMapping("/rag/collection")
    public ResponseEntity<String> deleteCollection() {
        log.info("Received request to delete entire Chroma collection");
        ragAdminService.deleteCollection();
        return ResponseEntity.ok("Collection deleted successfully. Ready for new uploads.");
    }
}
